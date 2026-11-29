from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Generic, Iterator, Literal, TypeVar, TypedDict, cast, get_args
from numba import jit, prange

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, rand_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from tqdm import tqdm

from features import SEGMENT_DURATION_SECONDS, flatten_dict
from helpers import atomic_write, chunk_mean, close_memmaps
from qfm_inference import extract_and_infer_qfm_embeddings, extract_features
from qfm_training import compute_G1


T = TypeVar("T")

@dataclass
class Dataset(Generic[T]):
	X_train: list[np.ndarray]
	X_valid: list[np.ndarray]
	X_test: list[np.ndarray]
	y_train: list[T]
	y_valid: list[T]
	y_test: list[T]

N_chunks_GTZAN = (30 - SEGMENT_DURATION_SECONDS) // (SEGMENT_DURATION_SECONDS - 3) + 1  # 9 seconds clips with 3 seconds overlap
N_chunks_EmoMusic = (45 - SEGMENT_DURATION_SECONDS) // (SEGMENT_DURATION_SECONDS - 3) + 1  # 9 seconds clips with 3 seconds overlap
N_chunks_MTT = (29 - SEGMENT_DURATION_SECONDS) // (SEGMENT_DURATION_SECONDS - 3) + 1  # 9 seconds clips with 3 seconds overlap
MTT_INFERENCE_BATCH_SIZE = N_chunks_MTT * 256

ValidType = Literal["test", "combine"]
def extract_gtzan(path: str = "datasets/GTZAN", sample_rate: int = 22050, y_only=False, valid: ValidType = "combine", *, version: Literal["filtered", "stratified"] = "filtered") -> Dataset[str]:
	with open(f"{path}/train_{version}.txt", "r") as f:
		train_files = f.readlines()
	
	with open(f"{path}/valid_{version}.txt", "r") as f:
		valid_files = f.readlines()

	with open(f"{path}/test_{version}.txt", "r") as f:
		test_files = f.readlines()

	def get_genre(filename: str) -> str:
		return filename.split("/")[0]

	files = {
		"train": train_files,
		"valid": valid_files,
		"test": test_files,
	}

	X = {
		"train": [],
		"valid": [],
		"test": [],
	}

	Y = {
		"train": [],
		"valid": [],
		"test": [],
	}

	for split in ["train", "valid", "test"]:
		for f in files[split]:
			try:
					
				if (not y_only):
					audio, sr = librosa.load(f"{path}/Data/genres_original/{f.strip()}", sr=sample_rate)
					extract_chunks(sample_rate, get_genre(f), X[split], Y[split], audio, N_chunks_GTZAN)
				else:
					for _ in range(N_chunks_GTZAN):
						Y[split].append(get_genre(f))
			except Exception as e:
				print(f"Error loading audio file {f.strip()} for {split} split: {e}")

	if (valid == "combine"):
		X["train"].extend(X["valid"])
		Y["train"].extend(Y["valid"])

	return Dataset(
		X_train=X["train"],
		X_valid=X["valid"],
		X_test=X["test"],
		y_train=Y["train"],
		y_valid=Y["valid"],
		y_test=Y["test"],
	)

def extract_emomusic(path: str = "datasets/EmoMusic", sample_rate: int = 22050, y_only=False, valid: ValidType = "combine") -> Dataset[str]:

	data = pd.read_json(f"{path}/annotations/emomusic.json").transpose()
	
	X = {
		"train": [],
		"valid": [],
		"test": [],
	}

	Y = {
		"train": [],
		"valid": [],
		"test": [],
	}



	for index, song in data.iterrows():
		split = song["split"]
		annotations = song["extra"]["static_annotations"]
		arousal_valence = (float(annotations["mean_arousal"]), float(annotations["mean_valence"]))
		if (not y_only):
			audio, sr = librosa.load(f"{path}/clips_45sec/clips_45seconds/{index}.mp3", sr=sample_rate)
			extract_chunks(sample_rate, arousal_valence, X[split], Y[split], audio, N_chunks_EmoMusic)
		else:
			for _ in range(N_chunks_EmoMusic):
				Y[split].append(arousal_valence)

	if (valid == "combine"):
		X["train"].extend(X["valid"])
		Y["train"].extend(Y["valid"])

	return Dataset(
		X_train=X["train"],
		X_valid=X["valid"],
		X_test=X["test"],
		y_train=Y["train"],
		y_valid=Y["valid"],
		y_test=Y["test"],
	)

def extract_mtt(path: str = "datasets/MTT", sample_rate: int = 22050, y_only=False, valid: ValidType = "combine", load_audio=False) -> Dataset[np.ndarray]:
	files, audio_locations = _read_mtt_metadata(path)

	X = {
		"train": [],
		"valid": [],
		"test": [],
	}

	Y = {
		"train": [],
		"valid": [],
		"test": [],
	}

	for split in ["train", "valid", "test"]:
		if y_only:
			for line in files[split]:
				try:
					if line.strip() == "":
						continue
					audio_id, labels_str = line.strip().split("\t")
					labels = json.loads(labels_str)
					audio_locations[audio_id]
					Y[split].extend([labels] * N_chunks_MTT)
				except Exception as e:
					print(f"Error loading audio file {line.strip()} for {split} split: {e}")
		else:
			for audio_batch, label_batch in _iter_mtt_batches(
				path, split, sample_rate, files[split], audio_locations,
				MTT_INFERENCE_BATCH_SIZE, load_audio=load_audio
			):
				X[split].extend(audio_batch)
				Y[split].extend(label_batch)

	if (valid == "combine"):
		X["train"].extend(X["valid"])
		Y["train"].extend(Y["valid"])

	return Dataset(
		X_train=X["train"],
		X_valid=X["valid"],
		X_test=X["test"],
		y_train=Y["train"],
		y_valid=Y["valid"],
		y_test=Y["test"],
	)

def _read_mtt_metadata(path: str) -> tuple[dict[str, list[str]], dict[str, str]]:
	files = {}
	for split, filename in (
		("train", "train_gt_mtt.tsv"),
		("valid", "val_gt_mtt.tsv"),
		("test", "test_gt_mtt.tsv"),
	):
		with open(f"{path}/{filename}", "r") as f:
			files[split] = f.readlines()

	with open(f"{path}/index_mtt.tsv", "r") as f:
		audio_locations = {
			audio_id: audio_location
			for line in f
			if line.strip()
			for audio_id, audio_location in [line.strip().split("\t")]
		}

	return files, audio_locations

def _iter_mtt_batches(
	path: str,
	split: str,
	sample_rate: int,
	files: list[str],
	audio_locations: dict[str, str],
	batch_size: int,
	load_audio: bool = False
) -> Iterator[tuple[list[np.ndarray], list[np.ndarray]]]:
	audio_batch: list[np.ndarray] = []
	label_batch: list[np.ndarray] = []

	for line in files:
		try:
			if line.strip() == "":
				continue
			audio_id, labels_str = line.strip().split("\t")
			labels = json.loads(labels_str)
			filepath = audio_locations[audio_id]
			if (load_audio):
				audio, _ = librosa.load(
					f"{path}/MagnaTagATune/{filepath}",
					sr=sample_rate,
				)
			else:
				audio = np.zeros(0)
			for chunk_number in range(N_chunks_MTT):
				start = (SEGMENT_DURATION_SECONDS - 3) * chunk_number * sample_rate
				end = start + SEGMENT_DURATION_SECONDS * sample_rate
				audio_batch.append(audio[start:end])
				label_batch.append(labels)
			del audio
			if len(audio_batch) >= batch_size:
				yield audio_batch, label_batch
				audio_batch = []
				label_batch = []
		except Exception as e:
			print(f"Error loading audio file {line.strip()} for {split} split: {e}")

	if audio_batch:
		yield audio_batch, label_batch

def extract_chunks(sample_rate, y, X, Y, audio, N_chunks):
	for i in range(N_chunks):
		X.append(audio[(SEGMENT_DURATION_SECONDS - 3)*i*sample_rate:((SEGMENT_DURATION_SECONDS - 3)*i+SEGMENT_DURATION_SECONDS)*sample_rate])  # 9 seconds clips with 3 seconds overlap
		Y.append(y)

def _compute_mtt_qfm_embeddings(
	dataset_path,
	sample_rate,
	hop_size,
	qfm_path,
	clustering_method,
	task_dataset_name,
	valid,
	transformation_G,
	transformation_U,
	feature_sets_kept,
):
	files, audio_locations = _read_mtt_metadata(dataset_path)
	transformation_kwargs = {
		"transformation_G": transformation_G,
		"transformation_U": transformation_U,
	}
	if feature_sets_kept is not None:
		transformation_kwargs["feature_sets_kept"] = feature_sets_kept

	def process_split(split):
		feature_cache_path = Path(
			f"training/{task_dataset_name}_{split}_features.npz"
		)
		expected_rows = sum(bool(line.strip()) for line in files[split]) * N_chunks_MTT
		feature_cache_path.parent.mkdir(parents=True, exist_ok=True)

		cached_labels = None
		if feature_cache_path.is_file():
			with np.load(feature_cache_path) as cached_features:
				if (
					"__sampled__" in cached_features
					and bool(cached_features["__sampled__"])
					and "__labels__" in cached_features
				):
					cached_labels = [
						json.loads(label)
						for label in cached_features["__labels__"].tolist()
					]

		def process_batches(temp_dir):
			feature_maps = {}
			labels = []
			written_rows = 0
			tracks_per_batch = max(1, MTT_INFERENCE_BATCH_SIZE // N_chunks_MTT)

			def cache_features(batch_features):
				nonlocal written_rows
				batch_rows = next(iter(batch_features.values())).shape[0]
				if not feature_maps:
					for feature_name, feature in batch_features.items():
						memmap_path = Path(temp_dir) / f"{feature_name}.npy"
						feature_maps[feature_name] = np.lib.format.open_memmap(
							memmap_path,
							mode="w+",
							dtype=feature.dtype,
							shape=(expected_rows, *feature.shape[1:]),
						)

				for feature_name, feature in batch_features.items():
					feature_maps[feature_name][written_rows:written_rows + batch_rows] = feature
				written_rows += batch_rows

			try:
				batch_starts = range(0, len(files[split]), tracks_per_batch)
				for start in tqdm(
					batch_starts,
					total=(len(files[split]) + tracks_per_batch - 1) // tracks_per_batch,
					desc=f"MTT {split}",
					unit="batch",
				):
					file_batch = files[split][start:start + tracks_per_batch]
					for audio_batch, label_batch in _iter_mtt_batches(
						dataset_path,
						split,
						sample_rate,
						file_batch,
						audio_locations,
						MTT_INFERENCE_BATCH_SIZE,
						load_audio=True
					):
						batch_features = extract_features(
							audio_batch,
							sample_rate,
							hop_size,
							features_path=None,
						)
						cache_features(batch_features)
						labels.extend(label_batch)
						del audio_batch, label_batch, batch_features

				if not feature_maps:
					raise RuntimeError(f"No MTT audio files could be processed in the {split} split")

				def write_feature_cache(path):
					np.savez_compressed(
						path,
						**{
							feature_name: feature_map[:written_rows]
							for feature_name, feature_map in feature_maps.items()
						},
						__sampled__=np.asarray(True),
						__labels__=np.asarray(
							[json.dumps(label) for label in labels]
						),
					)

				atomic_write(feature_cache_path, write_feature_cache, ".tmp.npz")
				return labels
			finally:
				close_memmaps(feature_maps)

		if cached_labels is None:
			with TemporaryDirectory() as temp_dir:
				split_labels = process_batches(temp_dir)
		else:
			split_labels = cached_labels

		embeddings = extract_and_infer_qfm_embeddings(
			[],
			model_path=qfm_path,
			clustering_method=clustering_method,
			sample_rate=sample_rate,
			hop_size=hop_size,
			features_path=str(feature_cache_path),
			**transformation_kwargs,
		)
		return embeddings, split_labels

	dataset_name = qfm_path.split("/")[-1]
	train_embeddings, y_train = process_split("train")
	if transformation_G is None and transformation_U is None:
		np.save(
			f"training/{task_dataset_name}_train_embeddings_{clustering_method}_{dataset_name}.npy",
			train_embeddings,
		)

	if valid == "combine":
		valid_embeddings, y_valid = process_split("valid")
		if transformation_G is None and transformation_U is None:
			np.save(
				f"training/{task_dataset_name}_valid_embeddings_{clustering_method}_{dataset_name}.npy",
				valid_embeddings,
			)
		train_embeddings = np.concatenate((train_embeddings, valid_embeddings), axis=0)
		y_train.extend(y_valid)
		test_split = "test"
	else:
		test_split = "valid"

	test_embeddings, y_test = process_split(test_split)
	if transformation_G is None and transformation_U is None:
		np.save(
			f"training/{task_dataset_name}_{test_split}_embeddings_{clustering_method}_{dataset_name}.npy",
			test_embeddings,
		)

	return train_embeddings, test_embeddings, y_train, y_test

def compute_qfm_embeddings(dataset_path: str = "datasets/GTZAN", sample_rate: int = 22050, hop_size: int = 512, qfm_path = "training/fma_small", clustering_method = "kmeans", task_dataset_name="gtzan", extraction_function=extract_gtzan, valid: ValidType = "combine", transformation_G=None, transformation_U=None, feature_sets_kept=None):
	train_features_path = f"training/{task_dataset_name}_train_features.npz"
	valid_features_path = f"training/{task_dataset_name}_valid_features.npz"
	test_features_path = f"training/{task_dataset_name}_test_features.npz"

	if (extraction_function is extract_mtt and ((not Path(train_features_path).exists()) or (not Path(valid_features_path).exists()) or (not Path(test_features_path).exists()))):
		return _compute_mtt_qfm_embeddings(
			dataset_path,
			sample_rate,
			hop_size,
			qfm_path,
			clustering_method,
			task_dataset_name,
			valid,
			transformation_G,
			transformation_U,
			feature_sets_kept,
		)

	dataset = extraction_function(dataset_path, sample_rate, valid=valid)

	X_train = dataset.X_train
	y_train = dataset.y_train
	if (valid == "test"):
		X_test = dataset.X_valid
		y_test = dataset.y_valid
	else:
		X_test = dataset.X_test
		y_test = dataset.y_test

	dataset_name = qfm_path.split("/")[-1]

	transformation_kwargs = {
		"transformation_G": transformation_G,
		"transformation_U": transformation_U,
	}
	if feature_sets_kept is not None:
		transformation_kwargs["feature_sets_kept"] = feature_sets_kept

	train_embeddings = extract_and_infer_qfm_embeddings(X_train, model_path=qfm_path, clustering_method=clustering_method, sample_rate=sample_rate, hop_size=hop_size, features_path=train_features_path, **transformation_kwargs)
	if transformation_G is None and transformation_U is None:
		np.save(f"training/{task_dataset_name}_train_embeddings_{clustering_method}_{dataset_name}.npy", train_embeddings)

	if valid == "combine":
		valid_embeddings = extract_and_infer_qfm_embeddings(dataset.X_valid, model_path=qfm_path, clustering_method=clustering_method, sample_rate=sample_rate, hop_size=hop_size, features_path=valid_features_path, **transformation_kwargs)
		if transformation_G is None and transformation_U is None:
			np.save(f"training/{task_dataset_name}_valid_embeddings_{clustering_method}_{dataset_name}.npy", valid_embeddings)
		train_embeddings = np.concatenate((train_embeddings, valid_embeddings), axis=0)
		y_train = y_train + dataset.y_valid

	test_embeddings = extract_and_infer_qfm_embeddings(X_test, model_path=qfm_path, clustering_method=clustering_method, sample_rate=sample_rate, hop_size=hop_size, features_path=test_features_path if valid == "combine" else valid_features_path, **transformation_kwargs)
	test_split_name = "test" if valid == "combine" else "valid"
	if transformation_G is None and transformation_U is None:
		np.save(f"training/{task_dataset_name}_{test_split_name}_embeddings_{clustering_method}_{dataset_name}.npy", test_embeddings)

	return train_embeddings, test_embeddings, y_train, y_test

def compute_g1_embeddings(dataset_path: str = "datasets/GTZAN", sample_rate: int = 22050, hop_size: int = 512, task_dataset_name="gtzan", extraction_function=extract_gtzan, valid: ValidType = "combine"):

	dataset = extraction_function(dataset_path, sample_rate, valid=valid)

	X_train = dataset.X_train
	y_train = dataset.y_train
	if (valid == "test"):
		X_test = dataset.X_valid
		y_test = dataset.y_valid
	else:
		X_test = dataset.X_test
		y_test = dataset.y_test

	test_split_name = "test" if valid == "combine" else "valid"
	features_train = extract_features(X_train, sample_rate, hop_size, f"training/{task_dataset_name}_train_features.npz")
	features_test = extract_features(X_test, sample_rate, hop_size, f"training/{task_dataset_name}_{test_split_name}_features.npz")

	g1_train = flatten_dict(compute_G1.compute(features_train).result)
	g1_test = flatten_dict(compute_G1.compute(features_test).result)

	if valid == "combine":
		features_valid = extract_features(dataset.X_valid, sample_rate, hop_size, f"training/{task_dataset_name}_valid_features.npz")
		g1_valid = flatten_dict(compute_G1.compute(features_valid).result)
		g1_train = np.concatenate((g1_train, g1_valid), axis=0)

	return g1_train, g1_test, y_train, y_test
	
def compute_metrics_genre_classification(y_test, predictions, model):
	classes = model.classes_
	y_test_original = np.array(y_test[::N_chunks_GTZAN])
	y_true_binary = (y_test_original[:, None] == classes).astype(int)

	mean_predictions = chunk_mean(predictions, N_chunks_GTZAN)
	predictions_original = classes[np.argmax(mean_predictions, axis=1)]
	return accuracy_score(y_test_original, predictions_original), roc_auc_score(y_true_binary, mean_predictions, average="macro", multi_class="ovr"), average_precision_score(y_true_binary, mean_predictions, average="macro")

def _load_qfm_embeddings(dataset_path, sample_rate, hop_size, qfm_path, clustering_method, extraction_function, valid: ValidType = "combine", transformation_G=None, transformation_U=None, feature_sets_kept=None):
	dataset_name = qfm_path.split("/")[-1]
	task_dataset_name = Path(dataset_path).name
	train_path = Path(f"training/{task_dataset_name}_train_embeddings_{clustering_method}_{dataset_name}.npy")
	test_split_name = "test" if valid == "combine" else "valid"
	test_path = Path(f"training/{task_dataset_name}_{test_split_name}_embeddings_{clustering_method}_{dataset_name}.npy")
	valid_path = Path(f"training/{task_dataset_name}_valid_embeddings_{clustering_method}_{dataset_name}.npy")

	required_paths_exist = train_path.exists() and test_path.exists()
	if valid == "combine":
		required_paths_exist = required_paths_exist and valid_path.exists()
	if transformation_G is not None or transformation_U is not None:
		required_paths_exist = False

	if not required_paths_exist:
		train_embeddings, test_embeddings, y_train, y_test = compute_qfm_embeddings(
			dataset_path,
			sample_rate,
			hop_size,
			qfm_path,
			clustering_method,
			task_dataset_name=task_dataset_name,
			extraction_function=extraction_function,
			valid=valid,
			transformation_G=transformation_G,
			transformation_U=transformation_U,
			feature_sets_kept=feature_sets_kept,
		)
	else:
		train_embeddings = np.load(train_path)
		test_embeddings = np.load(test_path)
		dataset = extraction_function(dataset_path, sample_rate, y_only=True, valid=valid)
		y_train, y_test = dataset.y_train, dataset.y_test
		if valid == "combine":
			valid_embeddings = np.load(valid_path)
			train_embeddings = np.concatenate((train_embeddings, valid_embeddings), axis=0)
			y_train = y_train

	return train_embeddings, test_embeddings, y_train, y_test, dataset_name

def _load_or_train_model(train_embeddings, y_train, model_path: Path, model_factory: Callable, load_existing=False, train=True, save=True):
	if load_existing and model_path.exists():
		model = joblib.load(model_path)
	else:
		model = model_factory()
		if (train):
			model.fit(train_embeddings, y_train)
		if (save):
			atomic_write(model_path, lambda path: joblib.dump(model, path), ".tmp.joblib")

	return model

def _predict_model(model, test_embeddings, prediction_method):
	predictions = getattr(model, prediction_method)(test_embeddings)
	return predictions

def compute_metrics_genre_clustering(y_test, predictions):
	y_test_original = np.asarray(y_test)[::N_chunks_GTZAN]
	predictions_original = _chunk_majority_vote(predictions, N_chunks_GTZAN)

	# compute contingency matrix (also called confusion matrix)
	contingency_matrix = metrics.cluster.contingency_matrix(y_test_original, predictions_original)
	# compute purity
	purity = np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)  # type: ignore

	randindex = rand_score(predictions_original, y_test_original)

	return purity, randindex

@jit
def _chunk_majority_vote(predictions, chunks_per_item):
	predictions = np.asarray(predictions)
	chunks = predictions.reshape(-1, chunks_per_item)
	result = np.empty(chunks.shape[0], dtype=predictions.dtype)

	for i in prange(chunks.shape[0]):
		best_value = chunks[i, 0]
		best_count = 0
		for j in range(chunks.shape[1]):
			value = chunks[i, j]
			count = 0
			for k in range(chunks.shape[1]):
				if chunks[i, k] == value:
					count += 1
			if count > best_count:
				best_value = value
				best_count = count
		result[i] = best_value

	return result

@jit
def _r2_score(y_true, y_pred):
	y_true = np.asarray(y_true)
	y_pred = np.asarray(y_pred)
	residual_sum = np.sum((y_true - y_pred) ** 2)
	total_sum = np.sum((y_true - np.mean(y_true)) ** 2)
	return 1.0 if total_sum == 0.0 and residual_sum == 0.0 else 0.0 if total_sum == 0.0 else 1.0 - residual_sum / total_sum

def compute_metrics_emotion_recognition(y_test, predictions):
	y_test_original = np.asarray(y_test)[::N_chunks_EmoMusic]
	mean_predictions = chunk_mean(predictions, N_chunks_EmoMusic)

	arousal_r2 = _r2_score(y_test_original[:, 0], mean_predictions[:, 0])
	valence_r2 = _r2_score(y_test_original[:, 1], mean_predictions[:, 1])

	return arousal_r2, valence_r2

def compute_metrics_music_tagging(y_test, predictions):
	y_test_original = y_test[::N_chunks_MTT]
	mean_predictions = chunk_mean(predictions, N_chunks_MTT)
	return roc_auc_score(y_test_original, mean_predictions, average="macro", multi_class="ovr"), average_precision_score(y_test_original, mean_predictions, average="macro")

TaskType = Literal["genre_classification", "genre_clustering", "emotion_recognition", "music_tagging"]
EmbeddingsModel = Literal["QFM", "G1"]
TaskOptions = TypedDict("TaskOptions", {
	"task_dataset_name": str,
	"extraction_function": Callable,
	"model_factory": Callable,
	"scoring_function": Callable,
	"prediction_method": str,
	}
)

task_names = get_args(TaskType)

task_options: dict[TaskType, TaskOptions] = {
	"genre_classification": {
		"task_dataset_name": "gtzan",
		"extraction_function": extract_gtzan,
		"model_factory": lambda y_train: (lambda: LogisticRegression(max_iter=50000)),
		"scoring_function": compute_metrics_genre_classification,
		"prediction_method": "predict_proba",
	},
	"genre_clustering": {
		"task_dataset_name": "gtzan",
		"extraction_function": extract_gtzan,
		"model_factory": lambda y_train: (lambda: KMeans(n_clusters=len(set(y_train)))),
		"scoring_function": lambda y_test, predictions, model: compute_metrics_genre_clustering(y_test, predictions),
		"prediction_method": "predict",
	},
	"emotion_recognition": {
		"task_dataset_name": "EmoMusic",
		"extraction_function": extract_emomusic,
		"model_factory": lambda y_train: (lambda: MLPRegressor(hidden_layer_sizes=(1024,), max_iter=500)),
		"scoring_function": lambda y_test, predictions, model: compute_metrics_emotion_recognition(y_test, predictions),
		"prediction_method": "predict",
	},
	"music_tagging": {
		"task_dataset_name": "MTT",
		"extraction_function": extract_mtt,
		"model_factory": lambda y_train: (lambda: MLPClassifier(hidden_layer_sizes=(512,), max_iter=500)),
		"scoring_function": lambda y_test, predictions, model: compute_metrics_music_tagging(y_test, predictions),
		"prediction_method": "predict_proba",
	},

}

def downstream_task(
	task_name: TaskType,
	sample_rate: int = 22050,
	hop_size: int = 512,
	embeddings_model: EmbeddingsModel = "QFM",
	qfm_path: str = "training/fma_small",
	clustering_method: str = "kmeans",
	extraction_function=None,
	dataset_path: str | None = None,
	model_factory: Callable | None = None,
	scoring_function: Callable | None = None,
	prediction_method: str | None = None,
	load_existing: bool = False,
	valid: ValidType = "combine",
	task_dataset_name: str | None = None,
	transformation_G=None,
	transformation_U=None,
	feature_sets_kept=None,
	train=True,
	save=True
):
	if task_name not in task_names:
		raise ValueError(f"Unknown task_name: {task_name}")

	if (task_dataset_name is None):
		task_dataset_name = task_options[task_name]["task_dataset_name"]
	if (extraction_function is None):
		extraction_function = task_options[task_name]["extraction_function"]
	if (dataset_path is None):
		dataset_path = f"datasets/{task_dataset_name}"
	

	if embeddings_model == "QFM":
		train_embeddings, test_embeddings, y_train, y_test, dataset_name = _load_qfm_embeddings(
			dataset_path,
			sample_rate,
			hop_size,
			qfm_path,
			clustering_method,
			extraction_function,
			valid,
			transformation_G,
			transformation_U,
			feature_sets_kept,
		)
		model_path = Path(f"training/{task_name}_model_{clustering_method}_{dataset_name}.joblib")
	else:
		train_embeddings, test_embeddings, y_train, y_test = compute_g1_embeddings(
			dataset_path,
			sample_rate,
			hop_size,
			task_dataset_name,
			extraction_function,
			valid,
		)
		model_path = Path(f"training/{task_name}_model_G1.joblib")

	if (model_factory is None):
		_model_factory = task_options[task_name]["model_factory"](y_train)
	else:
		_model_factory = model_factory
	if (scoring_function is None):
		_scoring_function = task_options[task_name]["scoring_function"]
	else:
		_scoring_function = scoring_function
	
	if (prediction_method is None):
		prediction_method = task_options[task_name]["prediction_method"]
	model = _load_or_train_model(
		train_embeddings,
		y_train,
		model_path,
		_model_factory,
		load_existing=load_existing,
		train=train,
		save=save
	)
	predictions = _predict_model(model, test_embeddings, prediction_method)
	score = _scoring_function(y_test, predictions, model)
	return predictions, score, test_embeddings, model

if __name__ == "__main__":
	predictions, metrics, test_embeddings, model = downstream_task(
		task_name="genre_classification",
		embeddings_model="QFM",
		clustering_method="kmeans",
		load_existing=False,
		valid="combine",
	)
	print("Metrics", metrics)
 
