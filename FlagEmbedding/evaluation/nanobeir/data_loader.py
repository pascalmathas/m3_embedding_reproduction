import os
import json
import logging
import datasets
from tqdm import tqdm
from typing import List, Optional

from FlagEmbedding.abc.evaluation import AbsEvalDataLoader

logger = logging.getLogger(__name__)


class NanobeirEvalDataLoader(AbsEvalDataLoader):
    """
    Data loader class for Nanobeir.
    """
    
    _DATASETS = [
        "NanoArguAna",
        "NanoClimateFEVER",
        "NanoDBPedia",
        "NanoFEVER",
        "NanoFiQA2018",
        "NanoHotpotQA",
        "NanoMSMARCO",
        "NanoNFCorpus",
        "NanoNQ",
        "NanoQuoraRetrieval",
        "NanoSCIDOCS",
        "NanoSciFact",
        "NanoTouche2020",
    ]
    
    _LANGUAGES = [
        "ar",
        "de",
        "en",
        "es",
        "fr",
        "it",
        "no",
        "pt",
        "sv",
    ]

    def available_dataset_names(self) -> List[str]:
        """
        Get the available dataset names.
        Returns:
            List[str]: All the available dataset names (Dataset_Lang).
        """
        names = []
        for ds in self._DATASETS:
            for lang in self._LANGUAGES:
                names.append(f"{ds}_{lang}")
        return names

    def available_splits(self, dataset_name: str) -> List[str]:
        """
        Get the available splits.
        Args:
            dataset_name (str): Dataset name.
        Returns:
            List[str]: All the available splits for the dataset.
        """
        return ["test"]

    def _load_remote_corpus(
        self,
        dataset_name: str,
        save_dir: Optional[str] = None
    ) -> datasets.DatasetDict:
        """Load the corpus dataset from HF.
        Args:
            dataset_name (str): Name of the dataset (e.g. NanoQuoraRetrieval_fr).
            save_dir (Optional[str], optional): Directory to save the dataset. Defaults to ``None``.
        Returns:
            datasets.DatasetDict: Loaded datasets instance of corpus.
        """
        corpus = datasets.load_dataset(
            "lightonai/nanobeir-multilingual", 
            dataset_name,
            split="corpus",
            cache_dir=self.cache_dir,
            trust_remote_code=True,
            download_mode=self.hf_download_mode
        )

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "corpus.jsonl")
            corpus_dict = {}
            with open(save_path, "w", encoding="utf-8") as f:
                for data in tqdm(corpus, desc=f"Loading and Saving {dataset_name} corpus"):
                    docid = str(data["_id"])
                    title = data.get("title", "")
                    text = data["text"]
                    _data = {
                        "id": docid,
                        "title": title,
                        "text": text
                    }
                    corpus_dict[docid] = {
                        "title": title,
                        "text": text
                    }
                    f.write(json.dumps(_data, ensure_ascii=False) + "\n")
            logging.info(f"{self.eval_name} {dataset_name} corpus saved to {save_path}")
        else:
            corpus_dict = {
                str(data["_id"]): {"title": data.get("title", ""), "text": data["text"]} 
                for data in tqdm(corpus, desc=f"Loading {dataset_name} corpus")
            }
        return datasets.DatasetDict(corpus_dict)

    def _load_local_qrels(self, save_dir: str, dataset_name: Optional[str] = None, split: str = 'test') -> datasets.DatasetDict:
        """
        Override _load_local_qrels to handle potential file corruption from interrupted downloads.
        """
        checked_split = self.check_splits(split, dataset_name=dataset_name)
        if len(checked_split) == 0:
            raise ValueError(f"Split {split} not found in the dataset.")
        split = checked_split[0]

        qrels_path = os.path.join(save_dir, f"{split}_qrels.jsonl")
        
        if os.path.exists(qrels_path) and os.path.getsize(qrels_path) == 0:
            logger.warning(f"Qrels file {qrels_path} exists but is empty. Deleting and re-downloading.")
            os.remove(qrels_path)

        if self.force_redownload or not os.path.exists(qrels_path):
            logger.warning(f"Qrels not found or forced reload. Downloading to {save_dir}.")
            return self._load_remote_qrels(dataset_name=dataset_name, split=split, save_dir=save_dir)
        else:
            try:
                qrels_data = datasets.load_dataset('json', data_files=qrels_path, cache_dir=self.cache_dir)['train']
                
                if len(qrels_data) == 0:
                    raise ValueError("Loaded dataset is empty.")

                qrels = {}
                for data in qrels_data:
                    qid = data['qid']
                    if qid not in qrels:
                        qrels[qid] = {}
                    qrels[qid][data['docid']] = data['relevance']

                return datasets.DatasetDict(qrels)
            except Exception as e:
                logger.warning(f"Failed to load local qrels from {qrels_path}: {e}. Attempting to re-download.")
                return self._load_remote_qrels(dataset_name=dataset_name, split=split, save_dir=save_dir)

    def _load_remote_qrels(
        self,
        dataset_name: str,
        split: str = 'test',
        save_dir: Optional[str] = None
    ) -> datasets.DatasetDict:
        """Load the qrels from HF.
        Args:
            dataset_name (str): Name of the dataset (e.g. NanoQuoraRetrieval_fr).
            split (str, optional): Split of the dataset. Defaults to ``'test'``.
            save_dir (Optional[str], optional): Directory to save the dataset. Defaults to ``None``.
        Returns:
            datasets.DatasetDict: Loaded datasets instance of qrel.
        """
        base_dataset_name = dataset_name.rsplit('_', 1)[0]
        
        qrels_ds = datasets.load_dataset(
            "lightonai/nanobeir-multilingual",
            base_dataset_name,
            split="qrels",
            cache_dir=self.cache_dir,
            trust_remote_code=True,
            download_mode=self.hf_download_mode
        )

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{split}_qrels.jsonl")
            qrels_dict = {}
            with open(save_path, "w", encoding="utf-8") as f1:
                for data in tqdm(qrels_ds, desc=f"Loading and Saving {base_dataset_name} qrels"):
                    qid = str(data["query-id"])
                    docid = str(data["corpus-id"])
                    rel = int(data.get("score", 1))
                    
                    _data = {
                        "qid": qid,
                        "docid": docid,
                        "relevance": rel
                    }
                    if qid not in qrels_dict:
                        qrels_dict[qid] = {}
                    qrels_dict[qid][docid] = rel
                    f1.write(json.dumps(_data, ensure_ascii=False) + "\n")
            logging.info(f"{self.eval_name} {dataset_name} qrels saved to {save_path}")
            return datasets.DatasetDict(qrels_dict)
        else:
            qrels_dict = {}
            for data in tqdm(qrels_ds, desc=f"Loading {base_dataset_name} qrels"):
                qid = str(data["query-id"])
                docid = str(data["corpus-id"])
                rel = int(data.get("score", 1))
                
                if qid not in qrels_dict:
                    qrels_dict[qid] = {}
                qrels_dict[qid][docid] = rel
            return datasets.DatasetDict(qrels_dict)

    def _load_remote_queries(
        self,
        dataset_name: str,
        split: str = 'test',
        save_dir: Optional[str] = None
    ) -> datasets.DatasetDict:
        """Load the queries from HF.
        Args:
            dataset_name (str): Name of the dataset (e.g. NanoQuoraRetrieval_fr).
            split (str, optional): Split of the dataset. Defaults to ``'test'``.
            save_dir (Optional[str], optional): Directory to save the dataset. Defaults to ``None``.
        Returns:
            datasets.DatasetDict: Loaded datasets instance of queries.
        """
        queries_ds = datasets.load_dataset(
            "lightonai/nanobeir-multilingual",
            dataset_name,
            split="queries",
            cache_dir=self.cache_dir,
            trust_remote_code=True,
            download_mode=self.hf_download_mode
        )

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{split}_queries.jsonl")
            queries_dict = {}
            with open(save_path, "w", encoding="utf-8") as f1:
                for data in tqdm(queries_ds, desc=f"Loading and Saving {dataset_name} queries"):
                    qid = str(data["_id"])
                    query = data["text"]
                    
                    _data = {
                        "id": qid,
                        "text": query
                    }
                    queries_dict[qid] = query
                    f1.write(json.dumps(_data, ensure_ascii=False) + "\n")
            logging.info(f"{self.eval_name} {dataset_name} queries saved to {save_path}")
        else:
            queries_dict = {}
            for data in tqdm(queries_ds, desc=f"Loading {dataset_name} queries"):
                qid = str(data["_id"])
                query = data["text"]
                queries_dict[qid] = query
        return datasets.DatasetDict(queries_dict)
