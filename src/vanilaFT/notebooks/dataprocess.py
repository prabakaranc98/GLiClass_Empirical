import random
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class GLiClassDataset(Dataset):
    def __init__(
        self,
        examples,
        tokenizer,
        max_length=512,
        problem_type="multi_label_classification",
        architecture_type="uni-encoder",
        prompt_first=False,
        get_negatives=False,
        max_labels=50,
        labels_tokenizer=None,
        shuffle_labels=True,
    ):
        self.tokenizer = tokenizer
        self.labels_tokenizer = labels_tokenizer
        self.max_length = max_length
        self._data = examples
        self.problem_type = problem_type
        self.architecture_type = architecture_type
        self.prompt_first = prompt_first
        self.dataset_labels = self.collect_dataset_labels()
        self.get_negatives = get_negatives
        self.max_labels = max_labels
        self.shuffle_labels = shuffle_labels
        print("Total labels: ", len(self.dataset_labels))

    def collect_dataset_labels(self):
        dataset_labels = set()
        for example in self._data:
            dataset_labels.update(set(example["all_labels"]))
        return dataset_labels

    def prepare_labels(self, example, label2idx, problem_type):
        """
        For single_label_classification, return a plain Python int (not a 0-D tensor).
        For multi_label_classification, return a 1D float tensor.
        """
        if problem_type == "single_label_classification":
            # Return scalar int id (collator will create a LongTensor batch [B])
            return int(label2idx[example["true_labels"][0]])
        elif problem_type == "multi_label_classification":
            if isinstance(example["true_labels"], dict):
                labels = [
                    example["true_labels"].get(label, 0.0) for label in example["all_labels"]
                ]
            else:
                labels = [1.0 if label in example["true_labels"] else 0.0 for label in example["all_labels"]]
            return torch.tensor(labels, dtype=torch.float)
        else:
            raise NotImplementedError(f"{problem_type} is not implemented.")

    def prepare_prompt(self, example):
        prompt_texts = []
        for label in example["all_labels"]:
            label_tag = f"<<LABEL>>{str(label)}"
            prompt_texts.append(label_tag)
        prompt_texts.append("<<SEP>>")
        return prompt_texts

    def tokenize(self, texts):
        # Returns lists of ids/masks; collator will convert/pad to tensors
        tokenized_inputs = self.tokenizer(
            texts, truncation=True, max_length=self.max_length, padding="longest"
        )
        return tokenized_inputs

    def tokenize_labels(self, labels):
        # For bi-encoder branches where labels are tokenized separately
        tokenized_inputs = self.labels_tokenizer(
            labels, truncation=True, max_length=self.max_length, padding="longest"
        )
        return tokenized_inputs

    def tokenize_and_prepare_labels_for_uniencoder(self, example):
        if self.shuffle_labels:
            random.shuffle(example["all_labels"])
        input_text = self.prepare_prompt(example)
        if self.prompt_first:
            input_text = "".join(input_text) + str(example["text"])
        else:
            input_text = str(example["text"]) + "".join(input_text)
        label2idx = {label: idx for idx, label in enumerate(example["all_labels"])}

        tokenized_inputs = self.tokenize(input_text)
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)

        # Metadata (will be filtered by collator unless keep_meta=True)
        tokenized_inputs["labels_text"] = list(example["all_labels"])
        tokenized_inputs["input_texts"] = example["text"]
        return tokenized_inputs

    def tokenize_and_prepare_labels_for_encoder_decoder(self, example):
        if self.shuffle_labels:
            random.shuffle(example["all_labels"])
        class_texts = self.prepare_prompt(example)
        class_texts = "".join(class_texts)

        label2idx = {label: idx for idx, label in enumerate(example["all_labels"])}

        tokenized_inputs = self.tokenize(example["text"])
        tokenized_classes = self.tokenize(class_texts)
        tokenized_inputs["class_input_ids"] = tokenized_classes["input_ids"]
        tokenized_inputs["class_attention_mask"] = tokenized_classes["attention_mask"]
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)
        return tokenized_inputs

    def tokenize_and_prepare_labels_for_biencoder(self, example):
        if self.shuffle_labels:
            random.shuffle(example["all_labels"])

        def prepare_prompt(labels):
            prompt_texts = []
            for _ in labels:
                label_tag = f"<<LABEL>>"
                prompt_texts.append(label_tag)
            prompt_texts.append("<<SEP>>")
            return "".join(prompt_texts)

        input_text = example["text"]
        class_texts = list(example["all_labels"])

        if self.architecture_type == "bi-encoder-fused":
            prompt = prepare_prompt(class_texts)
            if self.prompt_first:
                input_text = f"{prompt} {input_text}"
            else:
                input_text = f"{input_text} {prompt}"

        tokenized_inputs = self.tokenize(input_text)
        tokenized_classes = self.tokenize_labels(class_texts)

        # Convert to tensors per sample (collator will pad to batch shape)
        tokenized_inputs["class_input_ids"] = torch.tensor(tokenized_classes["input_ids"])
        tokenized_inputs["class_attention_mask"] = torch.tensor(tokenized_classes["attention_mask"])

        label2idx = {label: idx for idx, label in enumerate(class_texts)}

        tokenized_inputs["labels_mask"] = torch.ones(len(class_texts), dtype=torch.float)
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)
        return tokenized_inputs

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        # Work on a shallow copy and copy labels list to avoid in-place mutation
        base = self._data[idx]
        example = dict(base)
        labels_list = list(base["all_labels"])  # copy

        if self.get_negatives and random.randint(0, 1):
            # Sample negatives from labels not in the example's current set
            available = list(self.dataset_labels - set(labels_list))
            max_neg = max(self.max_labels - len(labels_list), 1)
            if available:
                k = random.randint(1, min(max_neg, len(available)))
                labels_list += random.sample(available, k=k)

        # Replace with the local labels copy for this call
        example["all_labels"] = labels_list

        if self.architecture_type == "uni-encoder":
            model_inputs = self.tokenize_and_prepare_labels_for_uniencoder(example)
        elif self.architecture_type == "encoder-decoder":
            model_inputs = self.tokenize_and_prepare_labels_for_encoder_decoder(example)
        elif self.architecture_type in {"bi-encoder", "bi-encoder-fused"}:
            model_inputs = self.tokenize_and_prepare_labels_for_biencoder(example)
        else:
            raise NotImplementedError("This architecture type is not implemented.")
        return model_inputs


def pad_2d_tensor(key_data):
    """
    Pad a list of 2D tensors to have the same size along both dimensions; stack to [B, H, W].
    """
    if not key_data:
        raise ValueError("The input list 'key_data' should not be empty.")
    max_rows = max(tensor.shape[0] for tensor in key_data)
    max_cols = max(tensor.shape[1] for tensor in key_data)
    tensors = []
    for tensor in key_data:
        rows, cols = tensor.shape
        row_padding = max_rows - rows
        col_padding = max_cols - cols
        padded_tensor = torch.nn.functional.pad(
            tensor, (0, col_padding, 0, row_padding), mode="constant", value=0
        )
        tensors.append(padded_tensor)
    padded_tensors = torch.stack(tensors)
    return padded_tensors


class DataCollatorWithPadding:
    """
    Custom collator that:
      - Pads 1D sequences with pad_sequence.
      - Pads 2D tensors with pad_2d_tensor.
      - Stacks scalar ints/floats into 1D tensors; ints -> LongTensor (for single-label ids).
      - Filters out non-tensor metadata keys unless keep_meta=True.
    """

    def __init__(self, device=None, keep_meta=False):
        self.device = device
        self.keep_meta = keep_meta
        # Keys expected by model; extend as needed for your forward signature.
        self.allowed_keys = {
            "input_ids",
            "attention_mask",
            "labels",
            "class_input_ids",
            "class_attention_mask",
            "labels_mask",
            # add "token_type_ids" if your tokenizer returns them
        }

    def _to_device(self, x):
        return x.to(self.device) if (self.device is not None and isinstance(x, torch.Tensor)) else x

    def __call__(self, batch):
        keys = batch[0].keys()
        padded_batch = {}

        for key in keys:
            key_data = [item[key] for item in batch]

            # Optionally drop metadata keys so only model inputs remain
            if not self.keep_meta and key not in self.allowed_keys:
                continue

            # Tensors
            if isinstance(key_data[0], torch.Tensor):
                d = key_data[0].dim()
                if d == 0:
                    out = torch.stack(key_data)  # [B]
                elif d == 1:
                    out = pad_sequence(key_data, batch_first=True, padding_value=0)
                elif d == 2:
                    out = pad_2d_tensor(key_data)
                else:
                    out = torch.stack(key_data)  # assume shapes match
                padded_batch[key] = self._to_device(out)
                continue

            # Lists
            if isinstance(key_data[0], list):
                # If list of strings, treat as metadata (skip unless keep_meta=True)
                if len(key_data[0]) and isinstance(key_data[0][0], str):
                    if self.keep_meta:
                        padded_batch[key] = key_data
                    continue
                # Else assume list of ints (e.g., token ids); pad to equal length
                max_length = max(len(seq) for seq in key_data)
                out = torch.tensor(
                    [seq + [0] * (max_length - len(seq)) for seq in key_data], dtype=torch.long
                )
                padded_batch[key] = self._to_device(out)
                continue

            # Scalars
            if isinstance(key_data[0], int):
                out = torch.tensor(key_data, dtype=torch.long)  # labels as LongTensor
                padded_batch[key] = self._to_device(out)
                continue
            if isinstance(key_data[0], float):
                out = torch.tensor(key_data, dtype=torch.float)
                padded_batch[key] = self._to_device(out)
                continue

            # Strings
            if isinstance(key_data[0], str):
                if self.keep_meta:
                    padded_batch[key] = key_data
                continue

            # Unknown types -> drop or raise
            # raise TypeError(f"Unsupported data type for key {key}: {type(key_data[0])}")

        return padded_batch
