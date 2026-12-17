import inspect
from time import perf_counter

import joblib
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from tqdm import tqdm

from _accumulated_local_effects import accumulated_local_effects
from downstream_tasks import TaskName, compute_metrics_genre_classification, extract_gtzan, task_options
from features import FEATURE_NAMES, _flatten_feature_by_dimension, _restore_feature_shape, flatten_dict
from qfm_inference import extract_features, infer_qfm_embeddings

class ModelImportance:
	def __init__(self, dataset, score_func, model, dataset_name: str, qfm_path = "training/fma_small", clustering_method = "kmeans", greater_is_better: bool = True, response_method: str = "predict_proba"):
		self.model = model
		self.dataset = dataset
		self.qfm_path = qfm_path
		self.clustering_method = clustering_method
		self.response_method = response_method

		self.features_train = extract_features(dataset.X_train, sample_rate=22050, hop_size=512, features_path=f"training/{dataset_name}_train_features.npz")
		# self.features_train_df = self.convert_features_to_dataframe(self.features_train)

		self.features_test = extract_features(dataset.X_test, sample_rate=22050, hop_size=512, features_path=f"training/{dataset_name}_test_features.npz")
		self.features_test_df = self.convert_features_to_dataframe(self.features_test)
		self.feature_sets_test_df = self.convert_feature_sets_to_dataframe(self.features_test)


		self.pipeline = Pipeline([
			("conversion", FunctionTransformer(self.convert_features_to_dict, validate=False)),
			("embedding", FunctionTransformer(lambda X: infer_qfm_embeddings(X, model_path=self.qfm_path, clustering_method=self.clustering_method), validate=False)),
			("model", self.model)
		])

		self.score_func = make_scorer(lambda y_pred, y_true: score_func(
			y_pred,
			y_true,
			**({"model": self.model}
			if "model" in inspect.signature(score_func).parameters
			else {})
		), greater_is_better=greater_is_better, response_method=response_method)

		self.original_shapes = {key: arr.shape for key, arr in self.features_test.items()}

	def convert_features_to_dataframe(self, features: dict[str, np.ndarray]) -> pd.DataFrame:
		df = pd.concat(
			{
				key: pd.DataFrame(_flatten_feature_by_dimension(arr), columns=[f"{key}_{i}" for i in range(arr.shape[1])])
				for key, arr in features.items()
			},
			axis=1
		)

		df.columns = df.columns.map(lambda t: t[1])
		return df

	def convert_feature_sets_to_dataframe(self, features: dict[str, np.ndarray]) -> pd.DataFrame:
		data = {
			key: _flatten_feature_by_dimension(arr)
			for key, arr in features.items()
		}
		df = pd.DataFrame({
			key: [row.tolist() for row in array]
			for key, array in data.items()
		})
		return df

	def convert_features_to_dict(self, df: pd.DataFrame):
		# a = {}
		# for _key, cols in (
		# 				pd.Series(df.columns, index=df.columns)
		# 				.groupby(lambda col: col.rsplit("_", 1)[0], sort=False)
		# 				.agg(list)
		# 				.items()
		# 			):
		# 	key = str(_key).split("_")[0]
		# 	a[key] = df[cols].to_numpy()
		a = {
			col: np.stack(df[col].values) # type: ignore
			for col in df.columns
		}
		return a

	def plot_importances(self, importances, n_features_to_show = 10, errors=None):
		importances_per_metric = [dict(zip(importances,t)) for t in zip(*importances.values())]
		fig, ax = plt.subplots(len(importances_per_metric))
		if (len(importances_per_metric) == 1):
			ax = [ax]
			fig = [fig]

		sorted_idx = []
		for importance in importances_per_metric:
			idx = np.argsort(list(importance.values()))
			sorted_idx.append(idx)
			if (n_features_to_show > len(idx)):
				n_features_to_show = len(idx)
		
		first_and_last_idx = [np.concatenate([sorted_idx[i][:n_features_to_show // 2], sorted_idx[i][-n_features_to_show // 2:]]) for i in range(len(sorted_idx))]

		xerr = errors[first_and_last_idx] if errors is not None else None
		for i in range(len(importances_per_metric)):
			importance = importances_per_metric[i]
			ax[i].barh(np.array(list(importance.keys()))[first_and_last_idx[i]].tolist(), np.array(list(importance.values()))[first_and_last_idx[i]], xerr=xerr, align='center')
			ax[i].yaxis.set_inverted(True)
		return fig, ax

	def permutation_importance(self, n_features_to_show: int = 10, n_repeats=50):
		result = permutation_importance(self.pipeline, self.feature_sets_test_df, self.dataset.y_test, scoring=self.score_func, n_repeats=n_repeats, random_state=42, n_jobs=-1)
		n_metrics = result["importances_mean"].shape[1]
		sorted_idx = []
		for i in range(n_metrics):
			sorted_idx.append(result["importances_mean"][:, i].argsort())
		
		self.permutation_importance_result = result
		fig, ax = self.plot_importances({
			self.feature_sets_test_df.columns[i]: result["importances_mean"][i] for i in range(len(result["importances_mean"]))
		}, n_features_to_show)


		for j in range(n_metrics):
			print(f"Metric {j}:")
			for i in sorted_idx[j][::-1]:
				print(f"feature {self.feature_sets_test_df.columns[i]}: "
					f"{result['importances_mean'][i, j]:.3f}"
					f" +/- {result['importances_std'][i, j]:.3f}")

		return fig, ax


	
	def convert_dict_3d_to_dataframe(self, x: dict[str, np.ndarray]) -> pd.DataFrame:
		# return pd.DataFrame(
		# 	[
		# 		[np.array(cell) for cell in row]
		# 		for row in x.reshape(x.shape[0], x.shape[1], -1)
		# 	],
		# 	columns=self.features_test_df.columns
		# )
		return pd.DataFrame({
			key: [arr[i] for i in range(arr.shape[0])]
			for key, arr in x.items()
		})

	def shap_importance(self, class_idx_to_plot: int = 0, n_samples = 100, response_method=None):
		if (response_method is None):
			response_method = self.response_method
		def predict_fn(X):
			df = pd.DataFrame(X, columns=self.feature_sets_test_df.columns)
			data_rebuilt = {
				col: _flatten_feature_by_dimension(np.stack(df[col].to_numpy())) # type: ignore
				for col in df.columns
			}
			# x = np.stack(X.ravel()).reshape(*X.shape, -1)
			# reshaped = np.reshape(x, (x.shape[0], len(self.feature_sets_test_df.columns), -1))
			# df = pd.DataFrame(
			# 	_flatten_feature_by_dimension(reshaped),
			# 	columns=self.feature_sets_test_df.columns
			# )

			predictions = getattr(self.pipeline[1:], response_method)(data_rebuilt)
			return predictions

		class TimeSeriesMasker:
			def __init__(self, background_df):
				self.background = background_df.to_numpy(dtype=object)
				self.shape = self.background.shape
				self.clustering = None
	
			def __call__(self, mask, x):
				mask = np.asarray(mask, dtype=bool)
				x = np.asarray(x, dtype=object)
	
				n_background, n_features = self.background.shape
	
				# Start with the original input repeated for every background row.
				masked = np.empty((n_background, n_features), dtype=object)
	
				for j in range(n_features):
					masked[:, j] = [x[j]] * n_background
	
				# False means masked: replace those features using the
				# corresponding columns from each background row.
				for j in np.flatnonzero(~mask):
					masked[:, j] = self.background[:, j]
	
				return masked

		background_df = self.convert_dict_3d_to_dataframe(self.features_train)
		test_df = self.convert_dict_3d_to_dataframe(self.features_test)

		rng = np.random.default_rng(42)
		idx = rng.choice(
			len(background_df),
			size=min(n_samples, len(background_df)),
			replace=False
		)

		idx_test = rng.choice(
			len(test_df),
			size=min(n_samples, len(test_df)),
			replace=False
		)

		background = background_df.iloc[idx].copy()
		test = test_df.iloc[idx_test].copy()

		masker = TimeSeriesMasker(background)

		explainer = shap.Explainer(
			predict_fn,
			masker,
			feature_names=self.feature_sets_test_df.columns.to_list(),
		)

		shap_values = explainer(test, max_evals=2*len(test_df.columns) + 1) # type: ignore
		shap_values.feature_names = explainer.feature_names # pyright: ignore[reportAttributeAccessIssue]
		# class_shap = shap_values[..., class_idx_to_plot] # type: ignore

		# shap.plots.bar(class_shap)
		return explainer, shap_values

	def ale_importance(self, response_method=None, n_features_to_show: int = 10):
		if (response_method is None):
			response_method = self.response_method
		results = {}

		flattened_test = flatten_dict(self.features_test)

		def convert(X):
			X_3d = _restore_feature_shape(X, flattened_test.shape)
			X_dict = {}
			i = 0
			for feature_name in FEATURE_NAMES:
				original_length = self.features_test[feature_name].shape[1]
				X_dict[feature_name] = _flatten_feature_by_dimension(X_3d[:, i:i+original_length, :])
				i += original_length
			return X_dict
		ale_pipeline = Pipeline([
			("conversion", FunctionTransformer(lambda X: convert(X), validate=False)),
			("pipeline", self.pipeline[1:])
		])

		for i in tqdm(range(len(self.features_test_df.columns))):
			results[self.features_test_df.columns[i]] = accumulated_local_effects(ale_pipeline, flattened_test, i, response_method=response_method)
		main_importances = {feature_name: np.var(results[feature_name]["effects"], axis=1) for feature_name in results}
		# fig, ax = self.plot_importances({
		# 	 feature_name: tuple([main_importances[feature_name]]) for feature_name in results
		# }, n_features_to_show=n_features_to_show)
		return results, main_importances

def compute_permutation_importance(importance: ModelImportance, task_name, qfm_model_name, n_features_to_show=10, n_repeats=50, *args, **kwargs):
	importance.permutation_importance(n_features_to_show=n_features_to_show, n_repeats=n_repeats)
	r = importance.permutation_importance_result	
	

	np.savez(f"training/permutation_importance_{task_name}_{qfm_model_name}.npz", **r, columns=importance.feature_sets_test_df.columns) # pyright: ignore[reportArgumentType]
	return r

def compute_shap_importance(importance: ModelImportance, task_name, qfm_model_name, n_samples=2, response_method=None, *args, **kwargs):
		
	explainer, shap_values = importance.shap_importance(n_samples=n_samples, response_method=response_method)
	np.savez(f"training/shap_importance_{task_name}_{qfm_model_name}.npz", values=shap_values.values, base_values=shap_values.base_values, data=shap_values.data, feature_names=shap_values.feature_names)  # type: ignore
	return explainer, shap_values

def compute_ale_importance(importance: ModelImportance, task_name, qfm_model_name, response_method=None, n_features_to_show=10, *args, **kwargs):
	results, main_importances = importance.ale_importance(n_features_to_show=n_features_to_show, response_method=response_method)
	np.savez(f"training/ale_importance_{task_name}_{qfm_model_name}.npz", **results, main_importances=np.array(list(main_importances.values())), columns=importance.features_test_df.columns)
	return results, main_importances

importance_methods = {
	"permutation": compute_permutation_importance,
	"shap": compute_shap_importance,
	"ale": compute_ale_importance
}


def importance(importance_method, task_name: TaskName, qfm_path, clustering_method, response_method=None, greater_is_better=True, *args, **kwargs):
	options = task_options[task_name]
	dataset = options["extraction_function"](y_only=True)
	dataset_name = options["task_dataset_name"]
	qfm_dataset_name = qfm_path.split('/')[-1]
	qfm_model_name = f"{clustering_method}_{qfm_dataset_name}"
	model = joblib.load(f"training/{task_name}_model_{qfm_model_name}.joblib")
	score_func = options["scoring_function"]
	if response_method is None:
		response_method = options["prediction_method"]

	importance = ModelImportance(dataset, score_func, model, qfm_path=qfm_path, clustering_method=clustering_method, greater_is_better=greater_is_better, response_method=options["prediction_method"], dataset_name=dataset_name)
	result = importance_methods[importance_method](importance, task_name, qfm_model_name, response_method=response_method, *args, **kwargs)
	return result

if (__name__ == "__main__"):

	task = "genre_clustering"
	# started_at = perf_counter()
	# result = importance(importance_method="ale", task_name=task, qfm_path="training/fma_small", clustering_method="kmeans", response_method="auto") # pyright: ignore[reportArgumentType]
	# print(f"ale Importance computation for {task} took {perf_counter() - started_at:.2f} seconds")
	# started_at = perf_counter()
	# result = importance(importance_method="shap", task_name=task, qfm_path="training/fma_small", clustering_method="kmeans", n_samples=200) # pyright: ignore[reportArgumentType]
	# print(f"shap Importance computation for {task} took {perf_counter() - started_at:.2f} seconds")
	# task = "genre_clustering"
	# started_at = perf_counter()
	# result = importance(importance_method="ale", task_name=task, qfm_path="training/fma_small", clustering_method="kmeans", response_method="transform") # pyright: ignore[reportArgumentType]
	# print(f"ale Importance computation for {task} took {perf_counter() - started_at:.2f} seconds")
	started_at = perf_counter()
	result = importance(importance_method="shap", task_name=task, qfm_path="training/fma_small", clustering_method="kmeans", n_samples=200, response_method="transform") # pyright: ignore[reportArgumentType]
	print(f"shap Importance computation for {task} took {perf_counter() - started_at:.2f} seconds")
