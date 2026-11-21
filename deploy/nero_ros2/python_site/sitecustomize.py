"""Let ROS system Python process the dedicated runtime's editable installs."""

import os
from pathlib import Path
import site


runtime_site = os.environ.get("NERO_RUNTIME_SITE")
if runtime_site and Path(runtime_site).is_dir():
    # PYTHONPATH alone does not process .pth files created by pip install -e.
    site.addsitedir(runtime_site)
