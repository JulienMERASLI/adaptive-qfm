from itertools import combinations
from pathlib import Path
from typing import Literal, cast

import joblib
from numba import jit
import numpy as np
import scipy
import scipy.optimize
import scipy.sparse
from scipy.sparse.linalg import LinearOperator, lsmr
import scipy.special
from tqdm import tqdm
import os
import pandas as pd

from downstream_tasks import TaskType, ValidType, downstream_task, extract_gtzan, task_options
from features import FEATURE_NAMES, FeatureExtractor, _flatten_feature_by_dimension, flatten_dict
from qfm_inference import compute_wmf, infer_qfm_embeddings, postprocessing, transform
from qfm_training import _read_unigram_archive

def T(feature_sets_kept, feature_sets_length):
	blocks = []
	J = [i for i in range(len(feature_sets_kept)) if list(feature_sets_kept.values())[i]]
	for i_prime in J:
		blocks_iprime = []
		for i in range(len(feature_sets_length)):
			length_i = list(feature_sets_length.values())[i]
			length_iprime = list(feature_sets_length.values())[i_prime]
			if i == i_prime:
				block = np.eye(length_i)
			else: 
				block = np.zeros((length_iprime, length_i))
			blocks_iprime.append(block)
		blocks.append(blocks_iprime)

	return np.block(blocks)

def build_T_tilde(params, feature_sets_kept, feature_sets_length):
	blocks_A = []
	blocks_b = []
	J = [i for i in range(len(feature_sets_kept)) if list(feature_sets_kept.values())[i]]
	start = 0
	for i in range(len(feature_sets_length)):
		blocks_A_i = []
		length_i = list(feature_sets_length.values())[i]
		for i_prime in J:
			length_iprime = list(feature_sets_length.values())[i_prime]
			if i == i_prime:
				block_A = np.eye(length_i)
			else: 
				if (i in J):
					block_A = np.zeros((length_i, length_iprime))
				else:
					end = start + length_i * length_iprime
					block_A = params[start:end].reshape((length_i, length_iprime))
					start = end
			blocks_A_i.append(block_A)
		blocks_A.append(blocks_A_i)

		if (i in J):
			block_b = np.zeros((length_i, 1))
		else:
			end = start + length_i
			block_b = params[start:end].reshape((length_i, 1))
			start = end
		blocks_b.append(block_b)

	return np.block(blocks_A), np.vstack(blocks_b)

def build_T_tilde_adjoint(GA, Gb, feature_sets_kept, feature_sets_length):

	gradients = []

	J = [
		i for i in range(len(feature_sets_kept))
		if list(feature_sets_kept.values())[i]
	]

	row_start = 0

	for i in range(len(feature_sets_length)):

		length_i = list(feature_sets_length.values())[i]

		col_start = 0

		for i_prime in J:

			length_iprime = list(feature_sets_length.values())[i_prime]

			if i == i_prime:
				pass

			else:
				if i in J:
					pass

				else:
					block_grad = GA[
						row_start:row_start + length_i,
						col_start:col_start + length_iprime
					]

					gradients.append(block_grad.ravel())

			col_start += length_iprime

		if i in J:
			pass

		else:
			block_grad_b = Gb[
				row_start:row_start + length_i
			]

			gradients.append(block_grad_b.ravel())

		row_start += length_i

	return np.concatenate(gradients)


def build_transformation(A, b=None):
	if b is None:
		return lambda X, _: X @ A.T
	else:
		return lambda X, N: X @ A.T + np.outer(np.ones((N, 1)), b.T)

def compute_delta(X, X_tilde):
	deltaX = {
		feature_name: X_tilde[feature_name] - X[feature_name]
		for feature_name in X
	}
	return deltaX

def get_N_params(feature_sets_kept, feature_sets_length):
	Kprime = sum(feature_sets_length.values())
	Ktilde = sum([feature_sets_length[feature_name] for feature_name in feature_sets_kept if feature_sets_kept[feature_name]])
	return Ktilde * (Kprime - Ktilde), Kprime - Ktilde # blocks for i,j in J are identity for A, and 0 for b.

def compute_metrics_pseudoinverse(model, feature_sets_kept, Mi, Ki, model_factory = None, valid: ValidType = "combine", extraction_function=None, qfm_path="training/fma_small", clustering_method="kmeans", **kwargs):
	A_G = T(feature_sets_kept, Mi)
	A_G_tilde = np.transpose(A_G)
	transformation_G = build_transformation(A_G_tilde)

	A_U = T(feature_sets_kept, Ki)
	A_U_tilde = np.transpose(A_U)
	transformation_U = build_transformation(A_U_tilde)

	return test_transformations(A_U, A_G, transformation_U, transformation_G, model, model_factory, valid=valid, extraction_function=extraction_function, qfm_path=qfm_path, clustering_method=clustering_method, **kwargs), A_G_tilde, np.zeros((A_G.shape[1])), A_U_tilde, np.zeros((A_U.shape[1]))

@jit()
def matvec_matrix_operations(A, b, A0, b0, A1, B1, A2, B2, use_pseudoinverse):
	if (use_pseudoinverse):
		X1 = (A - A0).T
		X2 = (b - b0).T
	else:
		X1 = A.T
		X2 = b.T

	R = A1 @ X1 @ B1 + A2 @ X2 @ B2

	return R.ravel()

@jit()
def rmatvec_matrix_operations(z, m, n, A1, B1, A2, B2):
	Z = z.reshape(m, n)

	GA = B1 @ Z.T @ A1
	Gb = B2 @ Z.T @ A2
	return GA, Gb

def solve_matrix_least_squares(A1, B1, A2, B2, Y, feature_sets_kept, feature_sets_length, x0=None, use_pseudoinverse=True, damp: float = 0):
	# solve argmin ||A1 X1 B1 + A2 X2 B2 - Y||_F

	# Dimensions:
	# A1: (m, p1), X1: (p1, q1), B1: (q1, n)
	# A2: (m, p2), X2: (p2, q2), B2: (q2, n)
	# Y:  (m, n)

	m, p1 = A1.shape
	q1, n = B1.shape
	_, p2 = A2.shape
	q2, _ = B2.shape

	dtype = np.result_type(A1, B1, A2, B2, Y)

	n_params_A, n_params_b = get_N_params(feature_sets_kept, feature_sets_length)
	if (use_pseudoinverse):
		nvars = n_params_A + n_params_b
	else:
		nvars = p1*q1 + p2*q2

	A0, b0 = build_T_tilde(np.zeros(n_params_A + n_params_b), feature_sets_kept, feature_sets_length)

	def matvec(x):
		if (use_pseudoinverse):
			A, b = build_T_tilde(x, feature_sets_kept, feature_sets_length)
		else:
			A = x[:p1*q1].reshape((q1, p1))
			b = x[p1*q1:].reshape((q2, p2))

		
		return matvec_matrix_operations(A, b, A0, b0, A1, B1, A2, B2, use_pseudoinverse=use_pseudoinverse)

	def rmatvec(z):
		
		GA, Gb = rmatvec_matrix_operations(z, m, n, A1, B1, A2, B2)

		if (use_pseudoinverse):
			return build_T_tilde_adjoint(GA, Gb, feature_sets_kept, feature_sets_length)
		else:
			return np.concatenate([GA.ravel(), Gb.ravel()])
	
	# Matrix-free linear operator
	L = LinearOperator(
		shape=(m * n, nvars),
		matvec=matvec, # type: ignore
		rmatvec=rmatvec, # type: ignore
		dtype=dtype
	)

	c = matvec(np.zeros(nvars))

	if (use_pseudoinverse):
		Y_adjusted = Y.ravel() - c
	else:
		Y_adjusted = Y.ravel()

	# Solve min ||L x - Y||
	result = lsmr(L, Y_adjusted, x0=x0, damp=np.sqrt((m*n/nvars)*damp))

	x = result[0]

	if (use_pseudoinverse):
		X1, X2 = build_T_tilde(x, feature_sets_kept, feature_sets_length)
	else:
		X1 = x[:p1*q1].reshape((q1, p1))
		X2 = x[p1*q1:].reshape((q2, p2))

	return X1, X2, result

def optimization_G(features, feature_sets_kept, Mi, transformation_U, scalers, pca, old_T_G_tilde=None, use_pseudoinverse=True, damp: float = 0, qfm_path="training/fma_small", clustering_method="kmeans"):
	if (len([feature_name for feature_name in feature_sets_kept if feature_sets_kept[feature_name]]) == len(feature_sets_kept)):
		M = sum(Mi.values())
		return np.eye(M), np.zeros((M, 1))

	G = infer_qfm_embeddings(features, to_return="G1", feature_sets_kept=feature_sets_kept, model_path=qfm_path, clustering_method=clustering_method)	
	
	T_G = T(feature_sets_kept, Mi)

	N = list(G.values())[0].shape[0] # pyright: ignore[reportAttributeAccessIssue]
	ones = np.ones((N, 1))

	all_feature_sets = {feature_name: True for feature_name in FEATURE_NAMES}

	U = infer_qfm_embeddings(features, to_return="unigram", feature_sets_kept=feature_sets_kept, model_path=qfm_path, clustering_method=clustering_method)
	U_tilde = transform(U, lambda X: transformation_U(X, N), all_feature_sets, sparse_format=True) if transformation_U is not None else U

	W = compute_wmf(U, model_path=qfm_path)
	W_tilde = compute_wmf(U_tilde, model_path=qfm_path)
	deltaW = compute_delta(W, W_tilde)

	G_kept = transform(G, lambda X: build_transformation(T_G)(X, N), feature_sets_kept, G1=True)

	indices_G = []
	indices_W = []
	start = 0
	for feature_name in FEATURE_NAMES:
		Mi_ = Mi[feature_name]
		Di = deltaW[feature_name].shape[1]
		end = start + Mi_
		indices_G.append((start, end))
		start = end + Di
		indices_W.append((end, start))

	Dtotal = deltaW["qf_total"].shape[1]
	end = start + Dtotal
	indices_W.append((start, end))

	IQR_inverse = np.linalg.inv(np.diag(np.concatenate([scalers[feature_name].scale_ for feature_name in FEATURE_NAMES] + [scalers["qf_total"].scale_])))

	R = pca.components_.T

	Rprime = IQR_inverse @ R
	R_Gprime = np.concatenate([Rprime[start:end] for start, end in indices_G])
	R_Wprime = np.concatenate([Rprime[start:end] for start, end in indices_W])
	A1 = flatten_dict(G_kept)
	B1 = R_Gprime
	A2 = ones
	B2 = R_Gprime
	Y = flatten_dict(G) @ R_Gprime - flatten_dict(deltaW) @ R_Wprime # pyright: ignore[reportArgumentType]

	T_G = T(feature_sets_kept, Mi)

	if (old_T_G_tilde is not None):
		if (use_pseudoinverse):
			old_A_G_tilde, old_b_G_tilde = old_T_G_tilde
			x0 = build_T_tilde_adjoint(old_A_G_tilde, old_b_G_tilde, feature_sets_kept, Mi)
		else:
			old_A_G_tilde, old_b_G_tilde = old_T_G_tilde
			x0 = np.concatenate([old_A_G_tilde.ravel(), old_b_G_tilde.ravel()])
	else:
		x0 = None
	A_G_tilde, b_G_tilde, lsmr_result = solve_matrix_least_squares(A1, B1, A2, B2, Y, feature_sets_kept, Mi, x0=x0, use_pseudoinverse=use_pseudoinverse, damp=damp)

	return (A_G_tilde, b_G_tilde), lsmr_result

@jit()
def li_adjoint(A, Kprime, start, feature_name):
	if (feature_name == "qf_total"):
		return A
	A_Kprime = np.zeros((A.shape[0], Kprime))
	A_Kprime[:, start:start + A.shape[1]] = A
	return A_Kprime

@jit()
def diag_2d_to_3d(A):
	return A[:, :, None] * np.eye(A.shape[1])[None, :, :]

@jit()
def sigmoid(k, x):
	return 0.5 * (1.0 + np.tanh(0.5 * k * x))

@jit()
def compute_feature_gradient(Ui_tilde, Wi_tilde, Vi, X, alpha, lambda_,
							 k_sigmoid, use_pi_tilde_approx,
							 flattened_U_transformed, Kprime, start_Ki,
							 feature_name):
	Ui_tilde = np.asarray(Ui_tilde, dtype=np.float64)
	Wi_tilde = np.asarray(Wi_tilde, dtype=np.float64)
	Vi = np.asarray(Vi, dtype=np.float64)
	X = np.asarray(X, dtype=np.float64)
	flattened_U_transformed = np.asarray(flattened_U_transformed, dtype=np.float64)

	Di = Vi.shape[1]
	N = Ui_tilde.shape[0]
	Oi_tilde = 1 + alpha * Ui_tilde
	pi_tilde = (Ui_tilde > 0).astype(np.int64)

	to_inverse = np.empty((N, Di, Di))
	regularization = lambda_ * np.eye(Di)

	solved_X = np.empty((N, Di), dtype=X.dtype)
	for sample in range(N):
		to_inverse[sample] = Vi.T @ (Oi_tilde[sample, :, None] * Vi) + regularization
		solved_X[sample, :] = np.linalg.solve(to_inverse[sample], X[sample])

	solved_X_ViT = solved_X @ Vi.T
	diag_Xprime = solved_X_ViT * (pi_tilde - Wi_tilde @ Vi.T)

	li_star_diag_star_Xprime = li_adjoint(
		alpha * diag_Xprime,
		Kprime,
		start_Ki,
		feature_name,
	)
	q_total = li_star_diag_star_Xprime
	if (use_pi_tilde_approx):
		pi_tilde_approx = sigmoid(k_sigmoid, Ui_tilde)
		X_doubleprime = Oi_tilde * solved_X_ViT
		sigma_derivative = k_sigmoid * pi_tilde_approx * (1 - pi_tilde_approx)
		sigma_derivative_X_doubleprime = sigma_derivative * X_doubleprime
		li_star_sigma_derivative_X_doubleprime = li_adjoint(
			sigma_derivative_X_doubleprime,
			Kprime,
			start_Ki,
			feature_name,
		)
		q_total += li_star_sigma_derivative_X_doubleprime

	gradient_A = q_total.T @ flattened_U_transformed
	gradient_b = q_total.sum(axis=0)
	return gradient_A, gradient_b, to_inverse

def optimization_U(features, feature_sets_kept, Ki, transformation_G, scalers, pca, old_T_U_tilde=None, k_sigmoid=5, use_pi_tilde_approx=True, force_positive_parameters=False, damp=1e-3, check_conditioning=False, qfm_path="training/fma_small", clustering_method="kmeans"):
	N_params_A, N_params_b = get_N_params(feature_sets_kept, Ki)
	if (N_params_A + N_params_b == 0):
		return build_T_tilde([], feature_sets_kept, Ki)
	

	U = cast(dict, infer_qfm_embeddings(features, to_return="unigram", feature_sets_kept=feature_sets_kept, model_path=qfm_path, clustering_method=clustering_method))	
	W = compute_wmf(U, model_path=qfm_path)
	
	T_U = T(feature_sets_kept, Ki)

	N = list(W.values())[0].shape[0]

	all_feature_sets = {feature_name: True for feature_name in FEATURE_NAMES}

	G = infer_qfm_embeddings(features, to_return="G1", feature_sets_kept=feature_sets_kept, model_path=qfm_path, clustering_method=clustering_method)
	G_tilde = transform(G, lambda X: transformation_G(X, N), all_feature_sets, G1=True) if transformation_G is not None else G

	U_kept = transform(U, lambda X: build_transformation(T_U)(X, N), feature_sets_kept, sparse_format=True)

	indices_W = {}
	start = 0
	for feature_name in FEATURE_NAMES:
		Mi_ = G[f"{feature_name}_mean"].shape[1] + G[f"{feature_name}_std"].shape[1]
		Di = W[feature_name].shape[1]
		end = start + Mi_
		start = end + Di
		indices_W[feature_name] = ((end, start))

	Dtotal = W["qf_total"].shape[1]
	end = start + Dtotal
	indices_W["qf_total"] = ((start, end))

	IQR_inverse = np.linalg.inv(np.diag(np.concatenate([scalers[feature_name].scale_ for feature_name in FEATURE_NAMES] + [scalers["qf_total"].scale_])))

	wmf_models = {
		feature_name: joblib.load(f"{qfm_path}/wmf_{feature_name}.joblib")
		for feature_name in FEATURE_NAMES
	}
	wmf_models["qf_total"] = joblib.load(f"{qfm_path}/qf_total.joblib")
	V = {feature_name: wmf_models[feature_name].item_factors for feature_name in wmf_models}

	R = pca.components_.T

	Rprime = IQR_inverse @ R

	start_Ki = {"qf_total": 0}
	last_start_Ki = 0
	for feature_name in FEATURE_NAMES:
		start_Ki[feature_name] = last_start_Ki
		last_start_Ki += Ki[feature_name]
	Kprime = last_start_Ki

	flattened_U = cast(scipy.sparse.csr_matrix, flatten_dict(U, sparse=True))
	flattened_U_transformed = flattened_U.toarray() @ T_U.T
	E = postprocessing(scalers, pca, G, W)

	def to_optimize(theta):
		if (force_positive_parameters):
			T_U_tilde_parameters = scipy.special.softplus(theta)
		else:
			T_U_tilde_parameters = theta
		A_U_tilde, b_U_tilde = build_T_tilde(T_U_tilde_parameters, feature_sets_kept, Ki)
		U_tilde = transform(U_kept, lambda X: build_transformation(A_U_tilde, b_U_tilde)(X, N), all_feature_sets, sparse_format=True, dimensions={key: U[key].shape[1] for key in U})
		flattened_U_tilde = cast(scipy.sparse.csr_matrix, flatten_dict(U_tilde, sparse=True))
		W_tilde = compute_wmf(U_tilde, model_path=qfm_path)

		E_tilde = postprocessing(scalers, pca, G_tilde, W_tilde)
		deltaE = E_tilde - E

		deltaE_RprimeT = deltaE @ Rprime.T
		gradient_A = np.zeros((Kprime, T_U.shape[0]))
		gradient_b = np.zeros(Kprime)
		for feature_name in indices_W:
			start, end = indices_W[feature_name]
			Vi = V[feature_name]
			Di = Vi.shape[1]
			alpha = wmf_models[feature_name].alpha
			lambda_ = wmf_models[feature_name]. regularization
			Wi_tilde = W_tilde[feature_name]
			if (feature_name == "qf_total"):
				Ui_tilde = flattened_U_tilde.toarray()
			else:
				Ui_tilde = U_tilde[feature_name].toarray()
			X = deltaE_RprimeT[:, start:end]
			feature_gradient_A, feature_gradient_b, to_inverse = compute_feature_gradient(
				Ui_tilde,
				Wi_tilde,
				Vi,
				X,
				alpha,
				lambda_,
				k_sigmoid,
				use_pi_tilde_approx,
				flattened_U_transformed,
				Kprime,
				start_Ki[feature_name],
				feature_name,
			)

			if (check_conditioning):
				cond = np.linalg.cond(to_inverse)
				if (np.max(cond) > 1e6):
					print(f"ill-conditioned matrix for feature {feature_name} with condition number {np.max(cond):.2e}")

			gradient_A += feature_gradient_A
			gradient_b += feature_gradient_b
		gradient = build_T_tilde_adjoint(gradient_A, gradient_b, feature_sets_kept, Ki)

		L = np.linalg.norm(deltaE)**2  / (N*E.shape[1]) + damp * np.linalg.norm(T_U_tilde_parameters)**2 / len(T_U_tilde_parameters)

		gradient = gradient / (N*E.shape[1]) +  damp * T_U_tilde_parameters / len(T_U_tilde_parameters)

		if (force_positive_parameters):
			gradient_theta = gradient * scipy.special.expit(theta)
		else:
			gradient_theta = gradient
		
		# print(f"loss: {L:.6f}, min: {np.min(T_U_tilde_parameters):.6f}, max: {np.max(T_U_tilde_parameters):.6f}, gradient norm: {np.linalg.norm(gradient_theta):.6f}, gradient max: {np.max(gradient_theta):.6f}")
		return L, 2*gradient_theta

	if (old_T_U_tilde is not None):
		old_A_U_tilde, old_b_U_tilde = old_T_U_tilde
		old_theta = build_T_tilde_adjoint(old_A_U_tilde, old_b_U_tilde, feature_sets_kept, Ki)
		if (force_positive_parameters):
			x0 = np.log(np.expm1(1e-4 + old_theta))  # Inverse of softplus
		else:
			x0 = old_theta
	else:
		x0 = np.zeros(N_params_A + N_params_b)

	result = scipy.optimize.minimize(to_optimize, x0, jac=True, method="L-BFGS-B")
	x = result.x

	if (force_positive_parameters):
		theta_opt = scipy.special.softplus(x)
	else:
		theta_opt = x
	T_tilde = build_T_tilde(theta_opt, feature_sets_kept, Ki)
	return T_tilde

def optimization_G_and_U(features_G, features_U, feature_sets_kept, Mi, Ki, scalers, pca, n_repeats=5, use_pseudoinverse=True, damp_G: float = 0, damp_U=1e-3, use_pi_tilde_approx=True, force_positive_parameters=False, damp=1e-3, check_conditioning=False, qfm_path="training/fma_small", clustering_method="kmeans"):
	T_G = T(feature_sets_kept, Mi)
	T_U = T(feature_sets_kept, Ki)

	A_G_tilde = T_G.T
	b_G_tilde = np.zeros((T_G.shape[1], 1))

	A_U_tilde = T_U.T
	b_U_tilde = np.zeros((T_U.shape[1], 1))

	T_U_tilde = build_transformation(A_U_tilde, b_U_tilde)
	T_G_tilde = build_transformation(A_G_tilde, b_G_tilde)

	for _ in tqdm(range(n_repeats)):
		(A_G_tilde, b_G_tilde), _ = optimization_G(features_G, feature_sets_kept, Mi, lambda U, N: T_U_tilde(U @ T_U.T, N), scalers, pca, old_T_G_tilde=(A_G_tilde, b_G_tilde), use_pseudoinverse=use_pseudoinverse, damp=damp_G, qfm_path=qfm_path, clustering_method=clustering_method)
		T_G_tilde = lambda G, N: G @ A_G_tilde.T + np.ones((N, 1)) @ b_G_tilde.T
		A_U_tilde, b_U_tilde = optimization_U(features_U, feature_sets_kept, Ki, lambda G, N: T_G_tilde(G @ T_G.T, N), scalers, pca, old_T_U_tilde=(A_U_tilde, b_U_tilde), damp=damp_U, use_pi_tilde_approx=use_pi_tilde_approx, force_positive_parameters=force_positive_parameters, check_conditioning=check_conditioning, qfm_path=qfm_path, clustering_method=clustering_method)
		T_U_tilde = lambda U, N: U @ A_U_tilde.T + np.ones((N, 1)) @ b_U_tilde.T 

	return A_G_tilde, b_G_tilde, A_U_tilde, b_U_tilde

def get_Mi_Ki(qfm_path = "training/fma_small", clustering_method = "kmeans"):
	unigram_archive_path = f"{qfm_path}/{clustering_method}_unigrams.npz"
	example_audio = np.random.rand(22050 * 9)
	example_features = FeatureExtractor(example_audio)
	Mi = {feature_name: 2*len(getattr(example_features, feature_name)) for feature_name in FEATURE_NAMES}
	unigram_archive = _read_unigram_archive(Path(unigram_archive_path), clustering_method)[1]
	Ki = {feature_name: len(unigram_archive[feature_name]) for feature_name in FEATURE_NAMES}

	return Mi, Ki

def _metrics_from_cached_transformations(model, feature_sets_kept, Mi, Ki, model_factory, transformations, valid: ValidType = "combine", extraction_function=None, **kwargs):
	T_G = T(feature_sets_kept, Mi)
	T_U = T(feature_sets_kept, Ki)
	A_G_tilde = transformations["A_G_tilde"]
	b_G_tilde = transformations.get("b_G_tilde")
	A_U_tilde = transformations["A_U_tilde"]
	b_U_tilde = transformations.get("b_U_tilde")

	T_G_tilde = build_transformation(A_G_tilde, b_G_tilde)
	T_U_tilde = build_transformation(A_U_tilde, b_U_tilde)

	return test_transformations(T_U, T_G, T_U_tilde, T_G_tilde, model, model_factory, valid=valid, extraction_function=extraction_function, **kwargs)

def _cached_subset_transformations(archive, subset_key):
	A_G_key = f"{subset_key}_A_G_tilde"
	b_G_key = f"{subset_key}_b_G_tilde"
	A_U_key = f"{subset_key}_A_U_tilde"
	b_U_key = f"{subset_key}_b_U_tilde"

	if A_G_key not in archive or A_U_key not in archive:
		return None

	return {
		"A_G_tilde": archive[A_G_key],
		"b_G_tilde": archive[b_G_key] if b_G_key in archive else None,
		"A_U_tilde": archive[A_U_key],
		"b_U_tilde": archive[b_U_key] if b_U_key in archive else None,
	}

def compute_importances_subsets(Mi, Ki, fn, model=None, model_factory = None, max_subset_size = len(FEATURE_NAMES) - 1, filename=None, overwrite=False, valid: ValidType = "combine", extraction_function=extract_gtzan, task_name: TaskType = "genre_classification", qfm_path="training/fma_small", clustering_method="kmeans", *args, **kwargs):
	feature_sets = {feature_name: True for feature_name in FEATURE_NAMES}
	metrics = {}
	embeddings = {}
	models = {}
	subsets = [list(combinations(feature_sets.keys(), r)) for r in range(1, max_subset_size + 1)]  
	subsets = [list(sublist) for g in subsets for sublist in g] 

	dataset = extraction_function(valid="test")
	dataset_extraction_function = lambda *args, **kwargs: dataset

	transformations = {}
	transformations_path = f"{qfm_path}/transformations_{filename}.npz" if filename is not None else None
	if transformations_path is not None and not overwrite and Path(transformations_path).is_file():
		with np.load(transformations_path) as archive:
			transformations = {key: archive[key].copy() for key in archive.files}

	for subset in tqdm(subsets):
		feature_sets_kept = feature_sets.copy()
		for feature_name in subset:
			feature_sets_kept[feature_name] = False

		subset_key = "_".join(subset)
		cached = _cached_subset_transformations(transformations, subset_key)

		if (type(model) == dict):
			if subset_key in model:
				_model = model[subset_key]
			else:
				_model = None
		else:
			_model = model

		if cached is not None:
			metric, embedding, _model = _metrics_from_cached_transformations(
				_model, feature_sets_kept, Mi, Ki, model_factory, cached, valid=valid, extraction_function=dataset_extraction_function, task_name=task_name, qfm_path=qfm_path, clustering_method=clustering_method)
		else:
			metric = None
			embedding = None

		if metric is None:
			if (fn is None):
				continue
			(metric, embedding, _model), A_G_tilde, b_G_tilde, A_U_tilde, b_U_tilde = fn(
				_model, feature_sets_kept, Mi, Ki,
				model_factory=model_factory, valid=valid, extraction_function=dataset_extraction_function, task_name=task_name, qfm_path=qfm_path, clustering_method=clustering_method, *args, **kwargs
			)
			cached = {
				"A_G_tilde": A_G_tilde,
				"b_G_tilde": b_G_tilde,
				"A_U_tilde": A_U_tilde,
				"b_U_tilde": b_U_tilde,
			}

		metrics[subset_key] = metric
		embeddings[subset_key] = embedding
		models[subset_key] = _model
		transformations[f"{subset_key}_A_G_tilde"] = cached["A_G_tilde"] # pyright: ignore[reportOptionalSubscript]
		transformations[f"{subset_key}_b_G_tilde"] = cached["b_G_tilde"] # pyright: ignore[reportOptionalSubscript]
		transformations[f"{subset_key}_A_U_tilde"] = cached["A_U_tilde"] # pyright: ignore[reportOptionalSubscript]
		transformations[f"{subset_key}_b_U_tilde"] = cached["b_U_tilde"] # pyright: ignore[reportOptionalSubscript]
		if transformations_path is not None:
			np.savez_compressed(transformations_path, **transformations)

	_, baseline, baseline_embeddings, _model = downstream_task(
		task_name=task_name,
		embeddings_model="QFM",
		extraction_function=dataset_extraction_function,
		model_factory=model_factory,
		qfm_path=qfm_path,
		clustering_method=clustering_method,
		load_existing=True,
		valid=valid,
		train=False,
		save=False
	)

	importances = {}
	losses = {}
	for subset_key in metrics:
		if (type(metrics[subset_key]) == tuple):
			for i in range(len(metrics[subset_key])):
				importances[f"{subset_key}_{i}"] = (baseline[i] - metrics[subset_key][i]) / baseline[i]
		else:
			importances[subset_key] = (baseline - metrics[subset_key]) / baseline
		losses[subset_key] = (1/np.prod(baseline_embeddings.shape)) * np.linalg.norm(baseline_embeddings - embeddings[subset_key])**2
	
	return metrics, importances, losses, models

def test_first_order_approximation(importances, max_subset_size = len(FEATURE_NAMES) - 1):
	feature_sets = {feature_name: True for feature_name in FEATURE_NAMES}
	subsets = [list(combinations(feature_sets.keys(), r)) for r in range(1, max_subset_size + 1)]  
	errors = []
	absolute_errors = []
	for i in range(2, max_subset_size + 1):
		errors_i = []
		absolute_errors_i = []
		for subset in subsets[i-1]:
			subset_key = "_".join(subset)
			approx_importance = np.sum([importances[feature_name] for feature_name in subset])
			actual_importance = importances[subset_key]
			error = (actual_importance - approx_importance) / actual_importance
			absolute_error = np.abs(error)
			errors_i.append(error)
			absolute_errors_i.append(absolute_error)
		errors.append(np.mean(errors_i))
		absolute_errors.append(np.mean(absolute_errors_i))

	@jit
	def compute_weighted_mean(errors):
		total_samples = np.sum([len(subset) for subset in subsets[1:]])
		weighted_mean = np.sum([errors[i] * len(subsets[i+1]) for i in range(len(errors))]) / total_samples
		return weighted_mean
	return {
		"errors": errors,
		"absolute_errors": absolute_errors,
		"mean_error": compute_weighted_mean(errors),
		"mean_absolute_error": compute_weighted_mean(absolute_errors),
	}



def load_model_and_features(n_samples = None, qfm_path="training/fma_small"):
	scalers = joblib.load(f"{qfm_path}/postprocessing_scalers.joblib")
	pca = joblib.load(f"{qfm_path}/postprocessing_pca.joblib")
	with np.load(f"{qfm_path}/sampled_features.npz") as cached_features:
		rng = np.random.default_rng(42)
		N = len(list(cached_features.values())[0])
		indices = rng.choice(N, size=n_samples, replace=False) if n_samples != None and n_samples < N else np.arange(N)
		features = {
			feature_name: cached_features[feature_name][indices]
			for feature_name in cached_features
		}
	flattened_features = {}

	for feature_name in features:
		flattened_features[feature_name] = _flatten_feature_by_dimension(features[feature_name])

	return scalers, pca, flattened_features

def test_transformations(T_U, T_G, T_U_tilde, T_G_tilde, model=None, model_factory=None, task_name: TaskType = "genre_classification", dataset_path=None, sample_rate=22050, hop_size=512, qfm_path="training/fma_small", clustering_method="kmeans", extraction_function=None, task_dataset_name=None, scoring_function=None, prediction_method=None, load_existing=False, valid: ValidType = "combine", feature_sets_kept=None, **kwargs):
	train = True
	if model is not None:
		model_factory = lambda: model
		train = False
		

	_, score, embeddings, model = downstream_task(
		task_name=task_name,
		embeddings_model="QFM",
		dataset_path=dataset_path,
		sample_rate=sample_rate,
		hop_size=hop_size,
		qfm_path=qfm_path,
		clustering_method=clustering_method,
		extraction_function=extraction_function,
		model_factory=model_factory,
		scoring_function=scoring_function,
		prediction_method=prediction_method,
		load_existing=load_existing,
		valid=valid,
		task_dataset_name=task_dataset_name,
		transformation_G=lambda G: T_G_tilde(G @ T_G.T, G.shape[0]),
		transformation_U=lambda U: T_U_tilde(U @ T_U.T, U.shape[0]),
		feature_sets_kept=feature_sets_kept,
		train=train,
		save=False
	)
	return score, embeddings, model


def compute_metrics_after_optimization_G(model, feature_sets_kept, Mi, Ki, T_U_tilde=None, model_factory=None, n_samples_G=None, valid: ValidType = "combine", extraction_function=None, use_pseudoinverse=True, lsmr_filename=None, damp=0, qfm_path="training/fma_small", clustering_method="kmeans", **kwargs):
	scalers, pca, flattened_features = load_model_and_features(n_samples_G, qfm_path=qfm_path)
	T_U = T(feature_sets_kept, Ki)
	if (T_U_tilde is None):
		T_U_tilde = lambda U, N: U @ np.transpose(T_U).T

	(A_G_tilde, b_G_tilde), lsmr_result = optimization_G(flattened_features, feature_sets_kept, Mi, lambda U, N: T_U_tilde(U @ T_U.T, N), scalers, pca, use_pseudoinverse=use_pseudoinverse, damp=damp, qfm_path=qfm_path, clustering_method=clustering_method)

	if (lsmr_filename is not None):
		joblib.dump(lsmr_result, f"{qfm_path}/lsmr_results_{lsmr_filename}.joblib")

	T_G = T(feature_sets_kept, Mi)

	T_G_tilde = lambda U, N: U @ A_G_tilde.T + np.ones((N, 1)) @ b_G_tilde.T

	return test_transformations(T_U, T_G, T_U_tilde, T_G_tilde, model, model_factory, valid=valid, extraction_function=extraction_function, qfm_path=qfm_path, clustering_method=clustering_method, **kwargs), A_G_tilde, b_G_tilde, T_U.T, np.zeros((T_U.shape[1]))

def compute_metrics_after_optimization_U(model, feature_sets_kept, Mi, Ki, T_G_tilde=None, model_factory=None, n_samples_U=10, valid: ValidType = "combine", extraction_function=None, use_pi_tilde_approx=True, force_positive_parameters=False, damp=1e-3, check_conditioning=False, qfm_path="training/fma_small", clustering_method="kmeans", **kwargs):
	scalers, pca, flattened_features = load_model_and_features(n_samples_U, qfm_path=qfm_path)
	T_G = T(feature_sets_kept, Mi)
	if (T_G_tilde is None):
		T_G_tilde = lambda G, N: G @ np.transpose(T_G).T

	A_U_tilde, b_U_tilde = optimization_U(flattened_features, feature_sets_kept, Ki, lambda G, N: T_G_tilde(G @ T_G.T, N), scalers, pca, damp=damp, use_pi_tilde_approx=use_pi_tilde_approx, force_positive_parameters=force_positive_parameters, check_conditioning=check_conditioning, qfm_path=qfm_path, clustering_method=clustering_method)


	T_U = T(feature_sets_kept, Ki)

	T_U_tilde = lambda U, N: U @ A_U_tilde.T + np.ones((N, 1)) @ b_U_tilde.T

	return test_transformations(T_U, T_G, T_U_tilde, T_G_tilde, model, model_factory, valid=valid, extraction_function=extraction_function, qfm_path=qfm_path, clustering_method=clustering_method, **kwargs), T_G.T, np.zeros((T_G.shape[1])), A_U_tilde, b_U_tilde

def compute_metrics_after_optimization_G_and_U(model, feature_sets_kept, Mi, Ki, model_factory=None, n_samples_G=1000, n_samples_U=100, n_repeats=3, valid: ValidType = "combine", extraction_function=None, use_pseudoinverse=True, damp_G=0, damp_U=1e-3, use_pi_tilde_approx=True, force_positive_parameters=False, check_conditioning=False, qfm_path="training/fma_small", clustering_method="kmeans", **kwargs):
	T_G = T(feature_sets_kept, Mi)
	T_U = T(feature_sets_kept, Ki)

	scalers, pcas, flattened_features_G = load_model_and_features(n_samples_G, qfm_path=qfm_path)
	scalers, pcas, flattened_features_U = load_model_and_features(n_samples_U, qfm_path=qfm_path)
	
	A_G_tilde, b_G_tilde, A_U_tilde, b_U_tilde = optimization_G_and_U(flattened_features_G, flattened_features_U, feature_sets_kept, Mi, Ki, scalers, pcas, n_repeats=n_repeats, use_pseudoinverse=use_pseudoinverse, damp_G=damp_G, damp_U=damp_U, use_pi_tilde_approx=use_pi_tilde_approx, force_positive_parameters=force_positive_parameters, check_conditioning=check_conditioning, qfm_path=qfm_path, clustering_method=clustering_method)
	T_U_tilde = build_transformation(A_U_tilde, b_U_tilde)
	T_G_tilde = build_transformation(A_G_tilde, b_G_tilde)

	return test_transformations(T_U, T_G, T_U_tilde, T_G_tilde, model, model_factory, valid=valid, extraction_function=extraction_function, qfm_path=qfm_path, clustering_mathod=clustering_method, **kwargs), A_G_tilde, b_G_tilde, A_U_tilde, b_U_tilde

def get_all_saved_transformations(path = "training/fma_small", limit=True):
	transformations = []
	filesinpath = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
	for file in filesinpath:
		if ("transformations" in file and "npz" in file):
			if (limit and "!" in file):
				continue
			key = file.split("transformations_")[1].split(".npz")[0]
			transformations.append(key)
	return transformations

def try_transformations(task_name: TaskType, limit=True, ignore_existing_models=True, transformations=None, max_subset_size=len(FEATURE_NAMES) - 1, overwrite_importances_and_losses=False, overwrite_models=False, qfm_path="training/fma_small", clustering_method="kmeans", valid: ValidType = "combine"):
	print(f"Trying all saved transformations for task {task_name}...")
	Mi, Ki = get_Mi_Ki(qfm_path=qfm_path, clustering_method=clustering_method)
	extraction_function = task_options[task_name]["extraction_function"]
	importances = {}
	losses = {}
	models = {}
	dataset = extraction_function(valid=valid)
	dataset_extraction_function = lambda *args, **kwargs: dataset

	models_path = f"{qfm_path}/models/{task_name}_models.joblib"
	importances_path = f"{qfm_path}/transformations_importances_{task_name}.csv"
	losses_path = f"{qfm_path}/transformations_losses_{task_name}.csv"
	all_transformations = get_all_saved_transformations(limit=limit)
	if (transformations is None):
		transformations = all_transformations
	if os.path.exists(models_path) and not overwrite_models:
		models = joblib.load(models_path)
	for file in all_transformations + transformations:
		if file in models:
			models_file = models[file]
			if ignore_existing_models:
				if os.path.exists(importances_path) and os.path.exists(losses_path):
					dataframe_importances = pd.read_csv(importances_path, index_col=0)
					dataframe_losses = pd.read_csv(losses_path, index_col=0)
					if file in dataframe_importances.columns and file in dataframe_losses.columns:
						importances[file] = dataframe_importances[file].to_dict()
						losses[file] = dataframe_losses[file].to_dict()
						continue
	for file in transformations:
		if file in models:
			if (file in importances and file in losses and not overwrite_importances_and_losses):
				continue
			models_file = models[file]
		else:
			models_file = None
		print(f"Computing importances for transformations in {file}...")
		_, importances_file, losses_file, models_file = compute_importances_subsets(Mi, Ki, None, model=models_file, filename=file, task_name=task_name, extraction_function=dataset_extraction_function, max_subset_size=max_subset_size, qfm_path=qfm_path, clustering_method=clustering_method)
		importances[file] = importances_file
		losses[file] = losses_file
		models[file] = models_file

		dataframe_importances = pd.DataFrame(importances)
		dataframe_importances.to_csv(importances_path)
		dataframe_losses = pd.DataFrame(losses)
		dataframe_losses.to_csv(losses_path)
		joblib.dump(models, models_path)

def try_damp_optimization(task_name: TaskType, to_optimize: Literal["G", "U"], min=-6, max=3, qfm_path="training/fma_small", clustering_method="kmeans", **kwargs):
	if (to_optimize == "G"):
		fn = compute_metrics_after_optimization_G
	else:
		fn = compute_metrics_after_optimization_U
	Mi, Ki = get_Mi_Ki(qfm_path=qfm_path, clustering_method=clustering_method)
	extraction_function = task_options[task_name]["extraction_function"]
	importances = {}
	losses = {}
	models = {}
	dataset = extraction_function(valid="test")
	dataset_extraction_function = lambda *args, **kwargs: dataset


	models_path = f"{qfm_path}/models/{task_name}_models_damp_{to_optimize}.joblib"

	r = range(min, max+1)
	for i in tqdm(r):
		key = f"{to_optimize}_samples={kwargs["n_samples"]}_damp=10^{i}"
		metrics_i, importances_i, losses_i, models_i = compute_importances_subsets(Mi, Ki, fn, filename=f"{key}!", extraction_function=dataset_extraction_function, model=None, lsmr_filename=key, damp=10**i, qfm_path=qfm_path, clustering_method=clustering_method, **kwargs)
		importances[key] = importances_i
		losses[key] = losses_i
		models[key] = models_i
		dataframe_importances = pd.DataFrame(importances)
		dataframe_importances.to_csv(f"{qfm_path}/transformations_importances_{task_name}_damp_{to_optimize}.csv")
		dataframe_losses = pd.DataFrame(losses)
		dataframe_losses.to_csv(f"{qfm_path}/transformations_losses_{task_name}_damp_{to_optimize}.csv")
		joblib.dump(models, models_path)

	if (to_optimize == "G"):
		lsmr_results = {}
		for i in r:
			lsmr_results[f"damp=10^{i}"] = joblib.load(f"{qfm_path}/lsmr_results_{to_optimize}_samples=1000_damp=10^{i}.joblib")
		joblib.dump(lsmr_results, f"{qfm_path}/lsmr_results_{to_optimize}_samples=1000_damp.joblib")
		for i in r:
			os.remove(f"{qfm_path}/lsmr_results_{to_optimize}_samples=1000_damp=10^{i}.joblib")

def combine_dataframes(task_name: TaskType, importances_dict, losses_dict, filename, qfm_path="training/fma_small"):
	importances_path = f"{qfm_path}/transformations_importances_{task_name}.csv"
	losses_path = f"{qfm_path}/transformations_losses_{task_name}.csv"
	if os.path.exists(importances_path) and os.path.exists(losses_path):
		dataframe_importances = pd.read_csv(importances_path, index_col=0)
		dataframe_losses = pd.read_csv(losses_path, index_col=0)
	else:
		print(f"No importances or losses found for task {task_name}.")
		return

	new_dataframe_importances = pd.DataFrame({filename: importances_dict})
	new_dataframe_losses = pd.DataFrame({filename: losses_dict})

	combined_dataframe_importances = pd.concat([dataframe_importances, new_dataframe_importances], axis=1)
	combined_dataframe_losses = pd.concat([dataframe_losses, new_dataframe_losses], axis=1)

	combined_dataframe_importances.to_csv(f"{qfm_path}/transformations_importances_{task_name}.csv")
	combined_dataframe_losses.to_csv(f"{qfm_path}/transformations_losses_{task_name}.csv")	



if (__name__ == "__main__"):
	def try_all(qfm_path, clustering_method, started=False):
		dataset = extract_gtzan(valid="combine", y_only=True)
		dataset_extraction_function = lambda *args, **kwargs: dataset
		Mi, Ki = get_Mi_Ki(qfm_path=qfm_path, clustering_method=clustering_method)
		if (not started):
			predictions, metrics, test_embeddings, model = downstream_task(
				task_name="genre_classification",
				embeddings_model="QFM",
				clustering_method=clustering_method,
				qfm_path=qfm_path,
				load_existing=False,
				valid="combine",
			)
			print(f"Metrics for genre classification: {metrics}")
			predictions, metrics, test_embeddings, model = downstream_task(
				task_name="genre_clustering",
				embeddings_model="QFM",
				clustering_method=clustering_method,
				qfm_path=qfm_path,
				load_existing=False,
				valid="combine",
			)
			print(f"Metrics for genre clustering: {metrics}")
			predictions, metrics, test_embeddings, model = downstream_task(
				task_name="emotion_recognition",
				embeddings_model="QFM",
				clustering_method=clustering_method,
				qfm_path=qfm_path,
				load_existing=False,
				valid="combine",
			)
			print(f"Metrics for emotion recognition: {metrics}")

			model = joblib.load(f"training/genre_classification_model_{clustering_method}_{qfm_path.split("/")[1]}.joblib")
			metrics, importances, losses, models = compute_importances_subsets(Mi, Ki, compute_metrics_after_optimization_U, filename="U_sigmoid_samples_U=100", extraction_function=dataset_extraction_function, model=model, n_samples_U=100, use_pi_tilde_approx=True, force_positive_parameters=False, qfm_path=qfm_path, clustering_method=clustering_method)
			metrics, importances, losses, models = compute_importances_subsets(Mi, Ki, compute_metrics_after_optimization_U, filename="U_no_sigmoid_samples_U=100", extraction_function=dataset_extraction_function, model=model, n_samples_U=100, use_pi_tilde_approx=False, force_positive_parameters=True, qfm_path=qfm_path, clustering_method=clustering_method)
			metrics, importances, losses, models = compute_importances_subsets(Mi, Ki, compute_metrics_pseudoinverse, filename="pseudoinverse", extraction_function=dataset_extraction_function, model=model,  qfm_path=qfm_path, clustering_method=clustering_method)


		try_transformations("genre_classification", qfm_path=qfm_path, clustering_method=clustering_method)
		try_transformations("genre_clustering", qfm_path=qfm_path, clustering_method=clustering_method)
		try_transformations("emotion_recognition", qfm_path=qfm_path, clustering_method=clustering_method)

	# try_all("training/fma_small", "gmm", started=True)
	try_all("training/fma_medium", "kmeans", started=True)
	
	
