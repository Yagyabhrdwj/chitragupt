import os
import struct
import logging
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("chitragupt.model_scanner")


class GGUFMetadata(BaseModel):
    file_path: str
    filename: str
    relative_path: str
    size_gb: float
    architecture: str = "unknown"
    model_name: str = "Unknown Model"
    quantization: str = "unknown"
    context_length: int = 4096
    block_count: int = 0
    head_count: int = 0
    head_count_kv: int = 0
    embedding_length: int = 0


def _read_gguf_string(f) -> Optional[str]:
    len_bytes = f.read(8)
    if not len_bytes or len(len_bytes) < 8:
        return None
    s_len = struct.unpack("<Q", len_bytes)[0]
    if s_len > 100000:
        return None
    b = f.read(s_len)
    return b.decode("utf-8", errors="replace")


def _read_gguf_value(f, val_type: int) -> Any:
    # GGUF types: UINT8=0, INT8=1, UINT16=2, INT16=3, UINT32=4, INT32=5, FLOAT32=6, BOOL=7, STRING=8, ARRAY=9, UINT64=10, INT64=11, FLOAT64=12
    if val_type == 0: return struct.unpack("<B", f.read(1))[0]
    elif val_type == 1: return struct.unpack("<b", f.read(1))[0]
    elif val_type == 2: return struct.unpack("<H", f.read(2))[0]
    elif val_type == 3: return struct.unpack("<h", f.read(2))[0]
    elif val_type == 4: return struct.unpack("<I", f.read(4))[0]
    elif val_type == 5: return struct.unpack("<i", f.read(4))[0]
    elif val_type == 6: return struct.unpack("<f", f.read(4))[0]
    elif val_type == 7: return struct.unpack("<?", f.read(1))[0]
    elif val_type == 8: return _read_gguf_string(f)
    elif val_type == 9:
        sub_type = struct.unpack("<I", f.read(4))[0]
        arr_len = struct.unpack("<Q", f.read(8))[0]
        if sub_type == 8: # Array of strings (tokens)
            for _ in range(arr_len):
                s_len = struct.unpack("<Q", f.read(8))[0]
                f.seek(s_len, os.SEEK_CUR)
            return f"<array of {arr_len} strings>"
        elif sub_type in [0, 1, 7]:
            f.seek(arr_len * 1, os.SEEK_CUR)
            return f"<array of {arr_len} bytes>"
        elif sub_type in [2, 3]:
            f.seek(arr_len * 2, os.SEEK_CUR)
            return f"<array of {arr_len} int16s>"
        elif sub_type in [4, 5, 6]:
            f.seek(arr_len * 4, os.SEEK_CUR)
            return f"<array of {arr_len} ints/floats>"
        else:
            f.seek(arr_len * 8, os.SEEK_CUR)
            return f"<array of {arr_len} items>"
    elif val_type == 10: return struct.unpack("<Q", f.read(8))[0]
    elif val_type == 11: return struct.unpack("<q", f.read(8))[0]
    elif val_type == 12: return struct.unpack("<d", f.read(8))[0]
    return None


def parse_gguf_metadata(path: str, base_dir: Optional[str] = None) -> GGUFMetadata:
    """Reads GGUF binary header and extracts structural architecture metadata."""
    abs_path = os.path.abspath(path)
    filename = os.path.basename(abs_path)
    try:
        rel_path = os.path.relpath(abs_path, base_dir) if base_dir else filename
    except ValueError:
        rel_path = filename
    size_gb = round(os.path.getsize(abs_path) / (1024 ** 3), 2)

    meta = GGUFMetadata(
        file_path=abs_path,
        filename=filename,
        relative_path=rel_path,
        size_gb=size_gb
    )

    # Infer quantization from filename if present
    name_upper = filename.upper()
    for q in ["Q6_K", "Q4_K_M", "Q4_K_S", "Q8_0", "Q5_K_M", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "BF16", "F16"]:
        if q in name_upper:
            meta.quantization = q
            break

    try:
        with open(abs_path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                logger.warning(f"File {filename} is not a valid GGUF file (magic={magic})")
                return meta

            version = struct.unpack("<I", f.read(4))[0]
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            metadata_kv_count = struct.unpack("<Q", f.read(8))[0]

            kv_map: Dict[str, Any] = {}
            for _ in range(metadata_kv_count):
                key = _read_gguf_string(f)
                if not key:
                    break
                val_type = struct.unpack("<I", f.read(4))[0]
                val = _read_gguf_value(f, val_type)
                kv_map[key] = val

            meta.architecture = kv_map.get("general.architecture", "unknown")
            meta.model_name = kv_map.get("general.name", filename)

            # Arch specific keys
            arch = meta.architecture
            if f"{arch}.context_length" in kv_map:
                meta.context_length = int(kv_map[f"{arch}.context_length"])
            if f"{arch}.block_count" in kv_map:
                meta.block_count = int(kv_map[f"{arch}.block_count"])
            if f"{arch}.attention.head_count" in kv_map:
                meta.head_count = int(kv_map[f"{arch}.attention.head_count"])
            if f"{arch}.attention.head_count_kv" in kv_map:
                meta.head_count_kv = int(kv_map[f"{arch}.attention.head_count_kv"])
            if f"{arch}.embedding_length" in kv_map:
                meta.embedding_length = int(kv_map[f"{arch}.embedding_length"])

    except Exception as e:
        logger.debug(f"Error parsing GGUF header for {filename}: {e}")

    return meta


class ModelScanner:
    """
    Recursively discovers GGUF models within the project's models/ directory
    and configured search pools.
    """

    def __init__(self, models_dir: str, additional_search_paths: Optional[List[str]] = None):
        self.models_dir = os.path.abspath(models_dir)
        self.additional_search_paths = [os.path.abspath(p) for p in (additional_search_paths or [])]
        self._ensure_models_directory()
        self._cache: Dict[str, GGUFMetadata] = {}

    def _ensure_models_directory(self) -> None:
        """Automatically creates models/ directory and initial subfolders if they do not exist."""
        os.makedirs(self.models_dir, exist_ok=True)
        for sub in ["Qwen", "Llama", "Gemma"]:
            os.makedirs(os.path.join(self.models_dir, sub), exist_ok=True)

    def scan(self, force_refresh: bool = False) -> Dict[str, GGUFMetadata]:
        """
        Recursively scans models/ and additional search paths for .gguf models.
        Returns a dict mapping model identifier (filename or relative path) to GGUFMetadata.
        """
        if force_refresh:
            self._cache.clear()

        found_models: Dict[str, GGUFMetadata] = {}
        paths_to_scan = [self.models_dir] + [p for p in self.additional_search_paths if os.path.exists(p)]

        for base in paths_to_scan:
            for root, _, files in os.walk(base):
                for f in files:
                    if f.lower().endswith(".gguf"):
                        full_path = os.path.join(root, f)
                        # Check cache
                        mtime = os.path.getmtime(full_path)
                        cache_key = f"{full_path}_{mtime}"
                        
                        if cache_key in self._cache:
                            meta = self._cache[cache_key]
                        else:
                            meta = parse_gguf_metadata(full_path, base_dir=self.models_dir)
                            self._cache[cache_key] = meta

                        # Key by filename and relative path
                        found_models[f] = meta
                        if meta.relative_path != f:
                            found_models[meta.relative_path] = meta

        return found_models

    def find_model(self, identifier: str) -> Optional[GGUFMetadata]:
        """Looks up a model by filename, relative path, or partial name."""
        models = self.scan()
        if identifier in models:
            return models[identifier]

        # Case insensitive check
        id_lower = identifier.lower()
        for k, meta in models.items():
            if k.lower() == id_lower or meta.filename.lower() == id_lower:
                return meta
            if id_lower in meta.filename.lower():
                return meta
        return None
