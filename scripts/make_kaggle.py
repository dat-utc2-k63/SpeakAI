"""
Script sinh SpeakAI-Kaggle-Setup.ipynb và SpeakAI-Kaggle-Run.ipynb (dual-GPU Kaggle).
%%writefile luôn phải là dòng ĐẦU TIÊN của cell -> mkdir tách thành cell riêng.
"""
import json
import os
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

INCLUDE_FILES = [
    "paths.py",
    "env_config.py",
    "backend_api.py",
    "configs/pronunciation.yaml",
    "data/audio_preprocess.py",
    "data/cmudict.py",
    "data/silence_split.py",
    "models/__init__.py",
    "models/asha_phonology.py",
    "models/l2_mdd_model.py",
    "models/checkpoint_utils.py",
    "models/ctc_aligner.py",
    "models/multitask_heads.py",
    "models/phoneme_graph.py",
    "models/pronunciation_model.py",
    "models/pronunciation_scorer.py",
    "models/transformer_encoder.py",
    "models/wavlm_encoder.py",
    "infer/__init__.py",
    "infer/asr_error_correction.py",
    "infer/device_utils.py",
    "infer/hybrid_nlp_scorer.py",
    "infer/lang_id.py",
    "infer/pipeline.py",
    "infer/pronunciation.py",
    "infer/transcribe.py",
    "classroom_lang/__init__.py",
    "classroom_lang/analyzer.py",
    "classroom_lang/cli.py",
    "speaker-diarize/speaker_diarize/__init__.py",
    "speaker-diarize/speaker_diarize/audio_io.py",
    "speaker-diarize/speaker_diarize/clustering.py",
    "speaker-diarize/speaker_diarize/denoise.py",
    "speaker-diarize/speaker_diarize/embedding.py",
    "speaker-diarize/speaker_diarize/pipeline.py",
    "speaker-diarize/speaker_diarize/segmentation.py",
]

# pronunciation.yaml đọc trực tiếp từ configs/pronunciation.yaml (single source of truth)
OVERRIDES = {}

def read_file(rel_path):
    abs_path = os.path.join(ROOT, rel_path.replace("/", os.sep))
    if not os.path.exists(abs_path):
        return None
    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

def code_cell(source_lines):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source_lines,
    }

def md_cell(lines):
    return {"cell_type": "markdown", "metadata": {}, "source": lines}

def writefile_cells(rel_path, content, base_dir="/kaggle/working/SpeakAI-Eval"):
    """
    Trả về 1 hoặc 2 cells:
    - Nếu cần mkdir: cell code Python cho mkdir TRƯỚC
    - Luôn cell %%writefile với magic là DÒNG ĐẦU TIÊN tuyệt đối
    """
    colab_path = f"{base_dir}/{rel_path}"
    parent = os.path.dirname(colab_path)
    
    result = []
    # Cell mkdir riêng biệt nếu cần
    if parent and parent != base_dir:
        result.append(code_cell([f"import os; os.makedirs('{parent}', exist_ok=True)"]))
    
    # Cell writefile: %%writefile PHẢI là dòng đầu tiên
    wf_lines = [f"%%writefile {colab_path}\n"]
    file_lines = content.split("\n")
    for i, line in enumerate(file_lines):
        if i < len(file_lines) - 1:
            wf_lines.append(line + "\n")
        else:
            wf_lines.append(line)  # dòng cuối không có 

    result.append(code_cell(wf_lines))
    return result


# =============================================================================
# 1. SETUP NOTEBOOK
# =============================================================================
setup_cells = [
    md_cell([
        "# SpeakAI-Eval — Setup Environment on Kaggle\n",
        "**Yêu cầu:** Thêm dataset `tnguynthnh142/speakai-models` vào Notebook.\n",
    ]),
]

setup_cells.append(code_cell([
    "import os\n",
    "TARGET_DIR = '/kaggle/working/SpeakAI-Eval'\n",
    "os.makedirs(f'{TARGET_DIR}/configs', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/data', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/models', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/infer', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/classroom_lang', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/speaker-diarize/speaker_diarize', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/pretrained_models', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/transformer_models', exist_ok=True)\n",
    "os.makedirs(f'{TARGET_DIR}/hf_cache', exist_ok=True)\n",
    "print('Directories created on Kaggle.')"
]))

setup_cells.append(md_cell(["---\n", "### Tải Source Code (Offline)"]))
for rel_path in INCLUDE_FILES:
    content = OVERRIDES.get(rel_path) or read_file(rel_path)
    if content is None:
        print(f"WARN: khong tim thay {rel_path}")
        continue
    for cell in writefile_cells(rel_path, content, base_dir="/kaggle/working/SpeakAI-Eval"):
        setup_cells.append(cell)

setup_cells.append(md_cell(["---\n", "### Tải model Speaker Diarization (ERes2Net-Large)"]))
setup_cells.append(code_cell([
    "import subprocess, sys, os\n",
    "try:\n",
    "    import numpy\n",
    "    np_ver = numpy.__version__\n",
    "except: np_ver = '2.0.2'\n",
    "print('Installing Rust (required for DeepFilterNet on Python 3.12)...')\n",
    "os.system(\"curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\")\n",
    "os.environ['PATH'] = f\"/root/.cargo/bin:{os.environ.get('PATH', '')}\"\n",
    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub', 'hf-transfer', 'addict', 'modelscope', 'deepfilternet'], check=True)\n",
    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-U', '-q', f'numpy=={np_ver}'], check=True)\n",
    "import os, re, shutil\n",
    "from modelscope.hub.snapshot_download import snapshot_download\n",
    "\n",
    "TARGET_DIR = '/kaggle/working/SpeakAI-Eval'\n",
    "ERES_MODEL_DIR = f'{TARGET_DIR}/speaker-diarize/pretrained_models/speech_eres2net_large_200k_sv_zh-cn_16k-common'\n",
    "\n",
    "def download_eres2net(dest_dir):\n",
    "    os.makedirs(dest_dir, exist_ok=True)\n",
    "    pt_path = os.path.join(dest_dir, 'pretrained_eres2net.pt')\n",
    "    cfg_path = os.path.join(dest_dir, 'configuration.json')\n",
    "    if os.path.isfile(pt_path) and os.path.getsize(pt_path) > 10000000 and os.path.isfile(cfg_path):\n",
    "        print('ERes2Net-Large model already exists and is valid.')\n",
    "        return\n",
    "    import urllib.request\n",
    "    base_url = 'https://www.modelscope.cn/models/iic/speech_eres2net_large_200k_sv_zh-cn_16k-common/resolve/master'\n",
    "    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}\n",
    "    # 1. Tải trực tiếp qua HTTP resolve URL (bỏ qua API REST để không bị lỗi 403 Rate-limit trên Kaggle)\n",
    "    try:\n",
    "        print('Downloading ERes2Net configuration.json directly via HTTP...')\n",
    "        req = urllib.request.Request(f'{base_url}/configuration.json', headers=headers)\n",
    "        with urllib.request.urlopen(req, timeout=30) as resp, open(cfg_path, 'wb') as f:\n",
    "            shutil.copyfileobj(resp, f)\n",
    "        print('Downloading pretrained_eres2net.pt (~116MB) directly via HTTP...')\n",
    "        req = urllib.request.Request(f'{base_url}/pretrained_eres2net.pt', headers=headers)\n",
    "        tmp_path = pt_path + '.tmp'\n",
    "        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, 'wb') as f:\n",
    "            shutil.copyfileobj(resp, f)\n",
    "        if os.path.exists(pt_path): os.remove(pt_path)\n",
    "        os.rename(tmp_path, pt_path)\n",
    "        print('ERes2Net-Large direct download done!')\n",
    "        return\n",
    "    except Exception as e:\n",
    "        print(f'Direct download notice ({e}), trying snapshot_download fallback...')\n",
    "    # 2. Fallback sang snapshot_download với ID mới iic/\n",
    "    try:\n",
    "        from modelscope.hub.snapshot_download import snapshot_download\n",
    "        snapshot_download('iic/speech_eres2net_large_200k_sv_zh-cn_16k-common', local_dir=dest_dir)\n",
    "        print('ERes2Net-Large snapshot_download done!')\n",
    "        return\n",
    "    except Exception as e:\n",
    "        print(f'snapshot_download notice ({e}), trying git clone fallback...')\n",
    "    # 3. Fallback sang git clone\n",
    "    os.system(f'git clone --depth 1 https://www.modelscope.cn/iic/speech_eres2net_large_200k_sv_zh-cn_16k-common.git {dest_dir}')\n",
    "    print('ERes2Net-Large download complete!')\n",
    "\n",
    "download_eres2net(ERES_MODEL_DIR)\n",
    "print('ALL SETUP COMPLETED!')"
]))

setup_cells.append(md_cell(["---\n", "### Tải Faster-Whisper Large-v3-Turbo, WavLM & DeepFilterNet vào Kaggle"]))
setup_cells.append(code_cell([
    "import os\n",
    "import torch\n",
    "import shutil\n",
    "from huggingface_hub import snapshot_download\n",
    "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n",
    "os.environ['HF_HUB_CACHE'] = '/tmp/hf_cache'\n",
    "\n",
    "TARGET_DIR = '/kaggle/working/SpeakAI-Eval'\n",
    "WHISPER_DIR = f'{TARGET_DIR}/pretrained_models/faster-whisper-large-v3-turbo'\n",
    "WAVLM_DIR = f'{TARGET_DIR}/pretrained_models/wavlm-large'\n",
    "\n",
    "def download_model(repo_id, local_dir, ignore_patterns):\n",
    "    import inspect\n",
    "    if not os.path.exists(local_dir) or len(os.listdir(local_dir)) == 0:\n",
    "        print(f'Downloading {repo_id} to {local_dir}...')\n",
    "        os.makedirs(local_dir, exist_ok=True)\n",
    "        dl_kw = {'repo_id': repo_id, 'local_dir': local_dir, 'ignore_patterns': ignore_patterns}\n",
    "        if 'local_dir_use_symlinks' in inspect.signature(snapshot_download).parameters:\n",
    "            dl_kw['local_dir_use_symlinks'] = False\n",
    "        snapshot_download(**dl_kw)\n",
    "        shutil.rmtree('/tmp/hf_cache', ignore_errors=True)\n",
    "        shutil.rmtree('/root/.cache/huggingface', ignore_errors=True)\n",
    "        print(f'Done downloading {repo_id}!')\n",
    "    else:\n",
    "        print(f'{repo_id} already exists in {local_dir}.')\n",
    "\n",
    "print('Downloading DeepFilterNet model (offline caching)...')\n",
    "import torchaudio\n",
    "import sys, types\n",
    "if not hasattr(torchaudio, 'backend'):\n",
    "    torchaudio.backend = types.ModuleType('torchaudio.backend')\n",
    "    sys.modules['torchaudio.backend'] = torchaudio.backend\n",
    "if not hasattr(torchaudio.backend, 'common'):\n",
    "    torchaudio.backend.common = types.ModuleType('torchaudio.backend.common')\n",
    "    sys.modules['torchaudio.backend.common'] = torchaudio.backend.common\n",
    "    torchaudio.backend.common.AudioMetaData = getattr(torchaudio, 'AudioMetaData', type('AudioMetaData', (), {}))\n",
    "from df.enhance import init_df\n",
    "init_df()\n",
    "shutil.rmtree('/tmp/hf_cache', ignore_errors=True)\n",
    "shutil.rmtree('/root/.cache/huggingface', ignore_errors=True)\n",
    "\n",
    "print('Downloading Faster-Whisper Large-v3-Turbo (mobiuslabsgmbh/faster-whisper-large-v3-turbo, offline caching)...')\n",
    "download_model('mobiuslabsgmbh/faster-whisper-large-v3-turbo', WHISPER_DIR, ['*.h5', '*.ot', '*.msgpack', '*.onnx', '*.mlmodel', '*coreml*', '*.tflite', '*.pb', '*.ckpt'])\n",
    "\n",
    "print('Downloading WavLM model (offline caching)...')\n",
    "download_model('microsoft/wavlm-large', WAVLM_DIR, ['*.h5', '*.ot', '*.msgpack', '*.onnx', '*.mlmodel', '*coreml*', '*.tflite', '*.pb', '*.ckpt'])\n",
    "\n",
    "print('Offline models ready!')\n"
]))

setup_cells.append(md_cell([
    "---\n",
    "## 📌 HƯỚNG DẪN KẾT NỐI SANG NOTEBOOK RUN (TRÁNH PHẢI TẢI LẠI MODEL)\n",
    "\n",
    "Mỗi notebook trên Kaggle chạy ở một máy ảo (session) hoàn toàn độc lập.\n",
    "Để notebook `SpeakAI-Kaggle-Run.ipynb` sử dụng được các model vừa tải về mà **KHÔNG BỊ TẢI LẠI (mất 5-10 phút)**, bạn chỉ cần:\n",
    "1. Ở notebook này (`SpeakAI-Kaggle-Setup.ipynb`), bấm nút **Save Version** (chọn **Save & Run All (Commit)**) -> Bấm **Save**.\n",
    "2. Khi quá trình commit hoàn thành, mở notebook **`SpeakAI-Kaggle-Run.ipynb`**.\n",
    "3. Ở cột bên phải (mục **Input**), bấm **+ Add Input** -> chọn tab **Notebook Outputs** (hoặc **Your Work**) -> chọn **`SpeakAI-Kaggle-Setup`**.\n",
    "4. Thêm **Kaggle Secrets** (`LLM_API_KEY` hoặc `DEEPSEEK_API_KEY` cho DeepSeek chính chủ) trong menu **Add-ons -> Secrets**.\n",
    "5. Toàn bộ model Faster-Whisper Large-v3-Turbo, WavLM và mã nguồn sẽ xuất hiện trong `/kaggle/input/`, notebook Run sẽ nạp offline trong **3 - 5 giây**!\n"
]))

# =============================================================================
# 2. RUN NOTEBOOK
# =============================================================================
run_cells = []
run_cells.append(md_cell([
    "# SpeakAI-Eval — Inference (Run Only)\n",
    "\n",
    "Notebook này chạy toàn bộ hệ thống đánh giá phát âm và hội thoại IELTS Speaking AI trên Kaggle (GPU NVIDIA T4 x 2 hoặc P100):\n",
    "- **ASR Engine**: `Faster-Whisper Large-v3-Turbo` (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, CTranslate2 float16 CUDA / int8 CPU, Beam Search 5)\n",
    "- **Speaker Diarization**: `TwoSpeakerSplitter` (ERes2Net-Large In-Domain Clustering + Dual Reference Role Mapping + DeepFilterNet3)\n",
    "- **Pronunciation Scoring**: `SpeechOcean762` (WavLM-Large + Phoneme Graph Attention GAT)\n",
    "- **Phonological Error Diagnosis**: `L2-MDD` (WavLM-Large + CTC Forced Alignment theo chuẩn ASHA)\n",
    "- **ASR Error Correction & Linguistic Scoring**: DeepSeek V4.1 Flash (`deepseek-flash` qua `api.deepseek.com`) + `spaCy (en_core_web_sm)` + `LanguageTool` + `wordfreq`\n",
    "- **Classroom Language Timeline**: `DeepFilterNet3 Denoise -> RmsVad Speech Gate -> Faster-Whisper Batched 1-Step Acoustic LID (EN / VI / Silence, Zero Hallucination)`\n",
    "\n",
    "Mã nguồn, models và checkpoint được đọc trực tiếp từ Kaggle Dataset hoặc tải tự động. Khóa API DeepSeek được nạp an toàn từ Kaggle Secrets (`LLM_API_KEY` / `DEEPSEEK_API_KEY`).\n"
]))

run_cells.append(code_cell([
    "# Cài đặt thư viện\n",
    "import subprocess, sys, os\n",
    "try:\n",
    "    import numpy\n",
    "    np_ver = numpy.__version__\n",
    "except: np_ver = '2.0.2'\n",
    "print('Installing Rust (required for DeepFilterNet on Python 3.12)...')\n",
    "os.system(\"curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\")\n",
    "os.environ['PATH'] = f\"/root/.cargo/bin:{os.environ.get('PATH', '')}\"\n",
    "pkgs = [\n",
    "    'torch>=2.1.0', 'torchaudio>=2.1.0', 'torch-geometric>=2.4.0',\n",
    "    'faster-whisper>=1.1.0', 'ctranslate2>=4.5.0',\n",
    "    'peft>=0.7.0', 'pyyaml>=6.0.1',\n",
    "    'numpy>=1.24.0', 'scipy>=1.10.0', 'soundfile>=0.12.1', 'nltk>=3.8.1',\n",
    "    'python-dotenv>=1.0.0', 'deepfilternet',\n",
    "    'addict', 'modelscope', 'speechbrain>=1.0.0', 'huggingface_hub>=0.23.0',\n",
    "    'hf-transfer', 'safetensors>=0.4.0', 'fastapi', 'uvicorn',\n",
    "    'python-multipart', 'requests>=2.31.0', 'nest-asyncio',\n",
    "    'language-tool-python', 'spacy', 'wordfreq',\n",
    "]\n",
    "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n",
    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + pkgs, check=True)\n",
    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-U', '-q', 'transformers>=4.45.0', 'accelerate>=0.26.0'], check=True)\n",
    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-U', '-q', f'numpy=={np_ver}'], check=True)\n",
    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
    "# Tải spaCy en_core_web_sm cho bộ chấm GRA/LR\n",
    "subprocess.run([sys.executable, '-m', 'spacy', 'download', 'en_core_web_sm', '-q'], check=False)\n",
    "import glob, site\n",
    "def _find_nvidia_lib_dirs():\n",
    "    dirs = []\n",
    "    for root_dir in list(site.getsitepackages()) + [site.getusersitepackages()]:\n",
    "        if not root_dir: continue\n",
    "        for sub in ('cudnn', 'cublas', 'cuda_runtime'):\n",
    "            d = os.path.join(root_dir, 'nvidia', sub, 'lib')\n",
    "            if os.path.isdir(d) and d not in dirs:\n",
    "                dirs.append(d)\n",
    "    for mod_name in ('nvidia.cudnn', 'nvidia.cublas', 'nvidia.cuda_runtime'):\n",
    "        try:\n",
    "            mod = __import__(mod_name, fromlist=['__path__'])\n",
    "            for p in getattr(mod, '__path__', []) or []:\n",
    "                ld = os.path.join(p, 'lib')\n",
    "                if os.path.isdir(ld) and ld not in dirs: dirs.append(ld)\n",
    "        except Exception:\n",
    "            pass\n",
    "    return dirs\n",
    "_nv_dirs = _find_nvidia_lib_dirs()\n",
    "_has_cudnn9 = any(glob.glob(os.path.join(d, 'libcudnn_ops.so.9*')) for d in _nv_dirs + ['/usr/lib/x86_64-linux-gnu', '/usr/local/cuda/lib64'])\n",
    "_has_cublas12 = any(glob.glob(os.path.join(d, 'libcublas.so.12*')) for d in _nv_dirs + ['/usr/lib/x86_64-linux-gnu', '/usr/local/cuda/lib64'])\n",
    "if not _has_cudnn9 or not _has_cublas12:\n",
    "    print('Installing nvidia-cudnn-cu12 & nvidia-cublas-cu12 (--no-deps) for CTranslate2 cuDNN 9...')\n",
    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'nvidia-cudnn-cu12', 'nvidia-cublas-cu12'], check=False)\n",
    "    _nv_dirs = _find_nvidia_lib_dirs()\n",
    "if _nv_dirs:\n",
    "    try:\n",
    "        with open('/etc/ld.so.conf.d/speakai_nvidia.conf', 'w') as _f:\n",
    "            _f.write('\\n'.join(_nv_dirs) + '\\n')\n",
    "        subprocess.run(['ldconfig'], check=False)\n",
    "    except Exception as _ld_err:\n",
    "        print(f'ldconfig notice: {_ld_err}')\n",
    "import transformers, faster_whisper, ctranslate2\n",
    "_cudnn_dirs = [d for d in _nv_dirs if glob.glob(os.path.join(d, 'libcudnn*.so.9*'))]\n",
    "print(f'Libraries installed! Transformers={transformers.__version__} | Faster-Whisper={faster_whisper.__version__} | CTranslate2={ctranslate2.__version__} | cuDNN9_dirs={_cudnn_dirs}')\n",
    "if not os.path.exists('/usr/local/bin/cloudflared'):\n",
    "    print('Downloading cloudflared...')\n",
    "    subprocess.run('wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared', shell=True, check=True)\n",
    "    subprocess.run('chmod +x /usr/local/bin/cloudflared', shell=True, check=True)\n",
]))

run_cells.append(md_cell(["---\n", "## Khởi tạo Pipeline từ Kaggle Input"]))
run_cells.append(code_cell([
    "import sys, os, types, ctypes, glob, site\n",
    "def _preload_kaggle_cudnn():\n",
    "    if not sys.platform.startswith('linux'): return\n",
    "    nv_dirs = []\n",
    "    for mod_name in ('nvidia.cudnn', 'nvidia.cublas', 'nvidia.cuda_runtime'):\n",
    "        try:\n",
    "            mod = __import__(mod_name, fromlist=['__path__'])\n",
    "            for p in getattr(mod, '__path__', []) or []:\n",
    "                for cand in (p, os.path.join(p, 'lib')):\n",
    "                    if os.path.isdir(cand) and cand not in nv_dirs: nv_dirs.append(cand)\n",
    "        except Exception: pass\n",
    "    for root_dir in list(site.getsitepackages()) + [site.getusersitepackages()]:\n",
    "        if not root_dir: continue\n",
    "        for sub in ('cudnn', 'cublas', 'cuda_runtime'):\n",
    "            cand = os.path.join(root_dir, 'nvidia', sub, 'lib')\n",
    "            if os.path.isdir(cand) and cand not in nv_dirs: nv_dirs.append(cand)\n",
    "    if nv_dirs:\n",
    "        cur_ld = [p for p in os.environ.get('LD_LIBRARY_PATH', '').split(':') if p]\n",
    "        os.environ['LD_LIBRARY_PATH'] = ':'.join([d for d in nv_dirs if d not in cur_ld] + cur_ld)\n",
    "    loaded = 0\n",
    "    for lib_name in ('libcudart.so.12', 'libcublasLt.so.12', 'libcublas.so.12', 'libcudnn.so.9', 'libcudnn_ops.so.9', 'libcudnn_cnn.so.9', 'libcudnn_adv.so.9', 'libcudnn_graph.so.9'):\n",
    "        for d in nv_dirs:\n",
    "            matches = [os.path.join(d, lib_name)] if os.path.isfile(os.path.join(d, lib_name)) else sorted(glob.glob(os.path.join(d, f'{lib_name}.*')))\n",
    "            if matches:\n",
    "                try:\n",
    "                    ctypes.CDLL(matches[0], mode=getattr(ctypes, 'RTLD_GLOBAL', 0))\n",
    "                    loaded += 1\n",
    "                    break\n",
    "                except OSError:\n",
    "                    pass\n",
    "    print(f'Preloaded {loaded} NVIDIA CUDA/cuDNN9 shared libs (dirs={len(nv_dirs)})')\n",
    "_preload_kaggle_cudnn()\n",
    "try:\n",
    "    import peft.import_utils\n",
    "    peft.import_utils.is_torchao_available = lambda: False\n",
    "except Exception: pass\n",
    "# Ensure torchaudio.backend compatibility for DeepFilterNet on torchaudio >= 2.1\n",
    "import torchaudio\n",
    "if not hasattr(torchaudio, 'backend'):\n",
    "    torchaudio.backend = types.ModuleType('torchaudio.backend')\n",
    "    sys.modules['torchaudio.backend'] = torchaudio.backend\n",
    "if not hasattr(torchaudio.backend, 'common'):\n",
    "    torchaudio.backend.common = types.ModuleType('torchaudio.backend.common')\n",
    "    sys.modules['torchaudio.backend.common'] = torchaudio.backend.common\n",
    "    torchaudio.backend.common.AudioMetaData = getattr(torchaudio, 'AudioMetaData', type('AudioMetaData', (), {}))\n",
    "SOURCE_DIR = None\n",
    "MODEL_DIR = None\n",
    "WHISPER_PATH = None\n",
    "PRONUNCIATION_PATH = None\n",
    "PRONUNCIATION_FALLBACK_PATH = None\n",
    "L2_MDD_PATH = None\n",
    "for search_dir in ['/kaggle/working', '/kaggle/input']:\n",
    "    for root, dirs, files in os.walk(search_dir):\n",
    "        if 'pretrained_models' in dirs and 'wavlm-large' in os.listdir(os.path.join(root, 'pretrained_models')):\n",
    "            if MODEL_DIR is None: MODEL_DIR = root\n",
    "        if 'infer' in dirs and 'speaker-diarize' in dirs:\n",
    "            if SOURCE_DIR is None: SOURCE_DIR = root\n",
    "        for w_dir_name in ('faster-whisper-large-v3-turbo', 'faster-whisper-large-v3'):\n",
    "            if w_dir_name in dirs:\n",
    "                w_cand = os.path.join(root, w_dir_name)\n",
    "                if WHISPER_PATH is None and os.path.isdir(w_cand) and os.path.isfile(os.path.join(w_cand, 'model.bin')) and os.path.isfile(os.path.join(w_cand, 'config.json')):\n",
    "                    WHISPER_PATH = w_cand\n",
    "        if 'pronunciation.pt' in files:\n",
    "            if PRONUNCIATION_PATH is None: PRONUNCIATION_PATH = os.path.join(root, 'pronunciation.pt')\n",
    "        if 'best_model.pt' in files and 'l2_mdd' not in root.lower():\n",
    "            if PRONUNCIATION_FALLBACK_PATH is None: PRONUNCIATION_FALLBACK_PATH = os.path.join(root, 'best_model.pt')\n",
    "        if 'l2_mdd_best.pt' in files:\n",
    "            if L2_MDD_PATH is None: L2_MDD_PATH = os.path.join(root, 'l2_mdd_best.pt')\n",
    "        elif 'l2_mdd.pt' in files:\n",
    "            if L2_MDD_PATH is None: L2_MDD_PATH = os.path.join(root, 'l2_mdd.pt')\n",
    "if not PRONUNCIATION_PATH and PRONUNCIATION_FALLBACK_PATH:\n",
    "    PRONUNCIATION_PATH = PRONUNCIATION_FALLBACK_PATH\n",
    "if not MODEL_DIR:\n",
    "    raise FileNotFoundError(\"Không tìm thấy thư mục 'pretrained_models/wavlm-large' trong dataset model.\")\n",
    "if not SOURCE_DIR:\n",
    "    raise FileNotFoundError(\"Không tìm thấy source code (infer, speaker-diarize) trong dataset setup.\")\n",
    "if not PRONUNCIATION_PATH:\n",
    "    raise FileNotFoundError(\"Không tìm thấy file 'pronunciation.pt' (hoặc 'best_model.pt') trong bất kỳ dataset nào.\")\n",
    "if L2_MDD_PATH:\n",
    "    print(f'✅ Tìm thấy L2-MDD checkpoint: {L2_MDD_PATH}')\n",
    "else:\n",
    "    print('⚠️ Không tìm thấy l2_mdd_best.pt — chỉ dùng pronunciation model')\n",
    "if WHISPER_PATH:\n",
    "    print(f'✅ Tìm thấy Faster-Whisper offline tại: {WHISPER_PATH}')\n",
    "else:\n",
    "    print('ℹ️ Không thấy Faster-Whisper offline — sẽ tự tải mobiuslabsgmbh/faster-whisper-large-v3-turbo qua hf-transfer.')\n",
    "sys.path.insert(0, SOURCE_DIR)\n",
    "sys.path.insert(0, f'{SOURCE_DIR}/speaker-diarize')\n",
    "os.chdir(SOURCE_DIR)\n",
    "\n",
    "# Nạp LLM_API_KEY / DEEPSEEK_API_KEY từ Kaggle Secrets vào môi trường runtime\n",
    "import env_config\n",
    "_rt_llm_key = env_config.get_llm_api_key()\n",
    "if _rt_llm_key:\n",
    "    os.environ['LLM_API_KEY'] = _rt_llm_key\n",
    "print(f'DeepSeek endpoint: {env_config.DEFAULT_LLM_ENDPOINT} | model: {env_config.DEFAULT_LLM_MODEL} | key_loaded: {bool(_rt_llm_key)}')\n",
    "\n",
    "# Lưu cache HuggingFace vào /kaggle/working (ổn định & có quyền ghi)\n",
    "os.environ['HF_HOME'] = '/kaggle/working/hf_cache'\n",
    "\n",
    "import torch\n",
    "import yaml\n",
    "from infer.pipeline import SpeakingPipeline\n",
    "from speaker_diarize.embedding import ERes2NetEmbedder\n",
    "\n",
    "num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0\n",
    "if num_gpus >= 2:\n",
    "    asr_dev, score_dev = 'cuda:0', 'cuda:1'\n",
    "elif num_gpus == 1:\n",
    "    asr_dev, score_dev = 'cuda:0', 'cuda:0'\n",
    "else:\n",
    "    asr_dev, score_dev = 'cpu', 'cpu'\n",
    "\n",
    "print(f'Writing runtime config (GPUs detected: {num_gpus}, asr={asr_dev}, score={score_dev})...')\n",
    "with open(f'{SOURCE_DIR}/configs/pronunciation.yaml', 'r', encoding='utf-8') as f:\n",
    "    cfg = yaml.safe_load(f)\n",
    "whisper_name = WHISPER_PATH if WHISPER_PATH else cfg.get('asr', {}).get('model_name', 'large-v3-turbo')\n",
    "cfg['asr']['engine'] = 'faster-whisper'\n",
    "cfg['asr']['model_name'] = whisper_name\n",
    "cfg['asr']['device'] = asr_dev\n",
    "cfg['inference']['device'] = score_dev\n",
    "cfg['project']['device'] = asr_dev\n",
    "cfg['wavlm']['model_name'] = f'{MODEL_DIR}/pretrained_models/wavlm-large'\n",
    "cfg['paths']['pronunciation_checkpoint'] = PRONUNCIATION_PATH\n",
    "if L2_MDD_PATH:\n",
    "    cfg['paths']['l2_mdd_checkpoint'] = L2_MDD_PATH\n",
    "os.makedirs('/kaggle/working/tmp_configs', exist_ok=True)\n",
    "tmp_config = '/kaggle/working/tmp_configs/pronunciation.yaml'\n",
    "with open(tmp_config, 'w', encoding='utf-8') as f:\n",
    "    yaml.dump(cfg, f)\n",
    "\n",
    "if num_gpus >= 2:\n",
    "    print('=== KHỞI TẠO PIPELINE PARALLELISM TRÊN 2 GPU (NVIDIA T4 x 2) ===')\n",
    "    print(f'  GPU 0 ({asr_dev}): Faster-Whisper Large-v3-Turbo + TwoSpeakerSplitter (ERes2Net + DFN3) + Registration Embedder')\n",
    "    print(f'  GPU 1 ({score_dev}): SpeechOcean762 (WavLM-large + GAT) + L2-MDD (WavLM-large + CTC)')\n",
    "elif num_gpus == 1:\n",
    "    print(f'=== KHỞI TẠO PIPELINE TRÊN 1 GPU ({asr_dev}) ===')\n",
    "else:\n",
    "    print('⚠️ Không phát hiện GPU CUDA — đang chạy trên CPU (rất chậm).')\n",
    "\n",
    "print(f'\\n[1/3] Loading Registration Model (ERes2Net) on {asr_dev}...')\n",
    "extract_embedder = ERes2NetEmbedder(device=asr_dev)\n",
    "print(f'✅ Registration Embedder ready on {asr_dev}!')\n",
    "\n",
    "print(f'\\n[2/3] Loading SpeakingPipeline (Whisper & Diarize on {asr_dev}, Scoring on {score_dev})...')\n",
    "pipeline = SpeakingPipeline(\n",
    "    config_path=tmp_config,\n",
    "    device=score_dev,\n",
    "    asr_device=asr_dev,\n",
    "    diarize_device=asr_dev,\n",
    "    l2_mdd_ckpt=L2_MDD_PATH,\n",
    ")\n",
    "print('✅ SpeakingPipeline ready!')\n",
    "\n",
    "import numpy as _np, traceback as _tb\n",
    "try:\n",
    "    pipeline._transcriber.transcribe_waveform(_np.zeros(16000, dtype=_np.float32), skip_vad_check=True)\n",
    "    print(f'✅ ASR Smoke Test OK (device={pipeline._transcriber.device}, compute={pipeline._transcriber.compute_type})')\n",
    "except Exception as _asr_smoke_err:\n",
    "    print(f'❌ ASR Smoke Test FAILED: {type(_asr_smoke_err).__name__}: {_asr_smoke_err}')\n",
    "    _tb.print_exc()\n",
    "    raise\n",
    "\n",
    "print('\\n[3/3] Preloading spaCy (en_core_web_sm) & LanguageTool JVM (tránh chờ 30-45s ở Task đầu tiên)...')\n",
    "from infer.hybrid_nlp_scorer import get_spacy_nlp, get_language_tool\n",
    "_nlp_ok = get_spacy_nlp() is not None\n",
    "_lt_ok = get_language_tool() is not None\n",
    "print(f'✅ NLP Preload done -> spaCy={_nlp_ok} | LanguageTool={_lt_ok}')\n",
    "\n",
    "print('🎉 ALL SYSTEMS READY!')\n"
]))

run_cells.append(md_cell([
    "---\n",
    "## Chạy Thử Đánh Giá Trực Tiếp (Interactive Evaluation)\n",
    "Bạn có thể chạy thử pipeline trực tiếp trên file audio trong Kaggle trước khi khởi động API server:\n"
]))
run_cells.append(code_cell([
    "# Ví dụ đánh giá trực tiếp file hội thoại mẫu Du.mp3 hoặc Sophia.mp3\n",
    "sample_audio = f'{SOURCE_DIR}/sample_audio/data_AI_Speaking/audio_2_nguoi/Sophia.mp3'\n",
    "if not os.path.exists(sample_audio):\n",
    "    sample_audio = f'{SOURCE_DIR}/docs/data_AI_Speaking/audio_2_nguoi/Sophia.mp3'\n",
    "if os.path.exists(sample_audio):\n",
    "    print(f'Đang đánh giá file mẫu: {sample_audio}...')\n",
    "    eval_res = pipeline.assess_conversation(sample_audio, use_asr=True, score_teacher=False)\n",
    "    student = eval_res.get('student') or eval_res.get('speakers', {}).get('B', {})\n",
    "    sents = student.get('sentences', [])\n",
    "    scored_turns = [s for s in sents if s.get('scored')]\n",
    "    print(f'\\n✅ Tổng số lượt nói được chấm: {len(scored_turns)} / {len(sents)} turns')\n",
    "    print('--- Bảng điểm 4 tiêu chí IELTS Speaking (Band 1.0 - 9.0) ---')\n",
    "    for k in ('total', 'p', 'fc', 'lr', 'gra'):\n",
    "        if k in student.get('scores', {}):\n",
    "            print(f'  {k.upper()}: {student[\"scores\"][k]}')\n",
    "else:\n",
    "    print('Bạn có thể truyền đường dẫn file audio bất kỳ vào pipeline.assess_conversation(audio_path)')\n"
]))

run_cells.append(md_cell([
    "---\n",
    "## Khởi chạy Backend API (FastAPI + Cloudflare Tunnel)\n",
    "- Khởi tạo Cloudflare Tunnel công khai kết nối máy chủ AI.\n",
    "- **Không cần cấu hình key Supabase trên Kaggle**: Sao chép link Cloudflare in ra ở bên dưới và dán vào: Trang Quản Trị (Admin) > Cài Đặt Hệ Thống > Kết Nối GPU.\n",
]))

# Pre-backend cell: start tunnel and register globals
run_cells.append(code_cell([
    "# Khởi chạy FastAPI Server trước, sau đó mở Cloudflare Tunnel (Không cần key Supabase)\n",
    "import builtins\n",
    "import os\n",
    "import threading\n",
    "import time\n",
    "import uvicorn\n",
    "import env_config\n",
    "import backend_api\n",
    "\n",
    "_llm_key = env_config.get_llm_api_key()\n",
    "if _llm_key:\n",
    "    os.environ['LLM_API_KEY'] = _llm_key\n",
    "try:\n",
    "    import spacy\n",
    "    spacy.load('en_core_web_sm')\n",
    "    _spacy_ok = True\n",
    "except Exception:\n",
    "    _spacy_ok = False\n",
    "print(f'Preflight -> LLM_API_KEY ({env_config.DEFAULT_LLM_MODEL}): {bool(_llm_key)} | spaCy en_core_web_sm: {_spacy_ok}')\n",
    "\n",
    "# Register notebook globals before starting server\n",
    "builtins.pipeline = pipeline\n",
    "builtins.extract_embedder = extract_embedder\n",
    "\n",
    "# Start FastAPI server in background thread first so port 8000 is listening\n",
    "config = uvicorn.Config(app=backend_api.app, host='0.0.0.0', port=8000, log_level='info')\n",
    "server = uvicorn.Server(config)\n",
    "server_thread = threading.Thread(target=server.run, daemon=True)\n",
    "server_thread.start()\n",
    "time.sleep(1.5)\n",
    "print('✅ FastAPI Server is listening on 0.0.0.0:8000')\n",
    "\n",
    "# Start Cloudflare Tunnel (HTTP/2 priority + fallback)\n",
    "PUBLIC_URL = backend_api.start_cloudflare_tunnel(8000)\n",
    "backend_api.PUBLIC_URL = PUBLIC_URL\n",
    "if PUBLIC_URL:\n",
    "    print('\\n' + '=' * 80)\n",
    "    print(f'🚀 CLOUDFLARE PUBLIC API URL: {PUBLIC_URL}')\n",
    "    print('👉 Hãy sao chép URL trên và dán vào: Web SpeakAI > Quản trị (Admin) > Cài đặt hệ thống > Kết nối GPU')\n",
    "    print('=' * 80 + '\\n')\n",
    "else:\n",
    "    print('⚠️ Running without Cloudflare tunnel (localhost only)')\n",
    "    print('👉 Web Vercel KHÔNG thể gọi tới localhost! Hãy kiểm tra:')\n",
    "    print('   1. Bật Internet = ON trong Kaggle Settings (Session options -> Internet).')\n",
    "    print('   2. Đọc log cloudflared phía trên để xem nguyên nhân chi tiết.')\n",
    "\n",
    "try:\n",
    "    while server_thread.is_alive():\n",
    "        time.sleep(1)\n",
    "except KeyboardInterrupt:\n",
    "    print('Shutting down FastAPI Server...')\n",
    "    server.should_exit = True\n",
    "    server_thread.join(timeout=5)\n",
]))

def save_notebook(cells, filename):
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out_path = os.path.join(ROOT.replace("/", os.sep), filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    print(f"Done -> {out_path} ({len(cells)} cells)")

save_notebook(setup_cells, "SpeakAI-Kaggle-Setup.ipynb")
save_notebook(run_cells, "SpeakAI-Kaggle-Run.ipynb")
