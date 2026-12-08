# The recipe's container image.
#
#   docker build -t <registry>/phishing-detection-recipe:<tag> .
#
# The image holds the code and its dependencies only. Downloaded files, records and runs live on a volume mounted at
# /workspace; pass RIVER_API_KEY at run time, never at build time.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# The recipe uses PyTorch on the CPU only, to capture the loss graph. With this index pip picks the CPU build; PyPI's
# default Linux wheel would add about 2.5 GiB of NVIDIA CUDA libraries under NVIDIA's own licence.
ENV PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /opt/phishing-detection-recipe
COPY pyproject.toml README.md LICENSE NOTICE.md DATA_LICENSES.md PROTOCOL.md ./
COPY src ./src

# A River client release with the features the recipe uses; --build-arg RIVER_CLIENT=... installs another.
ARG RIVER_CLIENT="river-client[custom-loss]>=0.23.0"
RUN pip install "${RIVER_CLIENT}" .

WORKDIR /workspace
CMD ["python", "-m", "phishing_detection_recipe", "--help"]
