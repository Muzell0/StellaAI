"""Silences harmless library noise so Stella's boot screen stays readable.

Import this BEFORE anything that pulls in torch, kokoro, or huggingface_hub.
Set STELLA_VERBOSE=1 to see everything again when debugging.
"""

import logging
import os
import warnings

if os.environ.get("STELLA_VERBOSE") != "1":
    # Hugging Face: Windows symlink warnings and "unauthenticated requests" nags.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    # torch: "Redirects are currently not supported in Windows or MacOs."
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    # Kokoro internals: LSTM dropout note and weight_norm deprecation.
    warnings.filterwarnings("ignore", message=r".*dropout option adds dropout.*")
    warnings.filterwarnings("ignore", message=r".*weight_norm.*deprecated.*")
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\..*")
    warnings.filterwarnings("ignore", message=r".*symlinks.*", module=r"huggingface_hub\..*")
