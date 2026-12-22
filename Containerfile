# academia's image for Intel Arc, academia:<version of pyproject.toml> (FUNCTIONAL-SPECS.md, part 4).
# Built with no image builder by build.py, which carries out these instructions with ctr and
# imports the result into a containerd namespace, from the repository's root, the build context:
#
#     python3 build.py
#
# build.py understands FROM, ARG, ENV, RUN, COPY and WORKDIR. Everything up to the last RUN makes
# one layer, kept between builds while none of it changes; each COPY after it is a small layer of
# its own, so a change to academia's code rebuilds only those. Every layer is stored compressed
# with zstd (FS-56).
#
# What is downloaded, each pinned here or in requirements.lock, was approved by the owner in
# drome's repository, where this image was built up to 0.9.1: ubuntu:24.04 from Docker Hub, and
# Ubuntu's own archive for what the build needs; Intel's GPU user space from the
# kobuk-team/intel-graphics archive; PyTorch's XPU build and its runtime wheels from
# download.pytorch.org; Transformers, PEFT, the MCP Python SDK and their dependencies from PyPI;
# llama.cpp from GitHub at a release tag; and Intel's oneAPI archive, apt.repos.intel.com/oneapi,
# its key checked against INTEL_KEY, for Intel's DPC++ compiler and oneMKL's SYCL development
# package at the minor version of the lock's intel-sycl-rt, with which academia's completer is
# built a second time, for SYCL. The build tools, these two among them, are removed before the
# image is finished, /opt/intel with them. The SYCL build runs on the Intel runtime the lock
# pins for PyTorch, in /opt/academia/venv/lib.

FROM docker.io/library/ubuntu:24.04@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852

ARG LLAMA_CPP=v0.8.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/xpu
ARG ONEAPI=2026.1
ARG INTEL_KEY=E9BF0AFC46D6E8B7DA5882F1BAC6F0C353D04109

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8
ENV HOME=/tmp
ENV PATH=/opt/academia/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV PYTHONPATH=/opt/academia/src
ENV PYTHONDONTWRITEBYTECODE=1
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HOME=/tmp/hf

# Python 3.12, and what the build needs.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates python3.12 python3.12-venv python3-pip \
      software-properties-common gpg-agent git cmake g++ make

# Intel's GPU user space: Level Zero and the compute runtime, which PyTorch's XPU backend loads.
RUN add-apt-repository -y ppa:kobuk-team/intel-graphics \
 && apt-get update \
 && apt-get install -y --no-install-recommends libze1 libze-intel-gpu1

# Intel's DPC++ compiler and oneMKL's SYCL development package, for the SYCL build below: build
# tools, removed at the end with the others.
RUN apt-get install -y --no-install-recommends curl \
 && curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB -o /tmp/intel.pub \
 && gpg --show-keys --with-colons /tmp/intel.pub | grep '^fpr:' | cut -d: -f10 | grep -qx "${INTEL_KEY}" \
 && gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg /tmp/intel.pub \
 && echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneAPI.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends intel-oneapi-compiler-dpcpp-cpp-${ONEAPI} intel-oneapi-mkl-sycl-devel-${ONEAPI}

# PyTorch's XPU build, Transformers, PEFT and the MCP SDK, at the versions of the lock.
COPY requirements.lock /opt/academia/requirements.lock
RUN python3.12 -m venv /opt/academia/venv \
 && /opt/academia/venv/bin/pip install --no-cache-dir --no-deps --index-url ${TORCH_INDEX} \
      --extra-index-url https://pypi.org/simple -r /opt/academia/requirements.lock

# llama.cpp at its release tag, built for the CPU with no machine-specific instructions:
# convert_hf_to_gguf.py with its own gguf-py, llama-quantize, the completion programs, and
# llama-tokenize, with which a pretrained model's GGUF is compared with its tokenizer (FS-27).
# Beside them academia's own completer, complete.cpp, built as llama-simple is: one model load for
# every case of a call of `answer` (FS-40). Then the completer alone again, with SYCL and Intel's
# compiler, installed stripped as academia-complete-sycl (FS-51).
COPY complete.cpp /opt/academia-complete.cpp
RUN git clone --depth 1 --branch ${LLAMA_CPP} https://github.com/ggml-org/llama.cpp /opt/llama.cpp-src \
 && cp /opt/academia-complete.cpp /opt/llama.cpp-src/examples/simple/academia-complete.cpp \
 && printf '\nadd_executable(academia-complete academia-complete.cpp)\ntarget_link_libraries(academia-complete PRIVATE llama)\ntarget_compile_features(academia-complete PRIVATE cxx_std_17)\nif(GGML_SYCL)\ntarget_compile_definitions(academia-complete PRIVATE ACADEMIA_SYCL)\ntarget_compile_options(academia-complete PRIVATE -fsycl)\ntarget_link_options(academia-complete PRIVATE -fsycl)\nendif()\n' >> /opt/llama.cpp-src/examples/simple/CMakeLists.txt \
 && cmake -S /opt/llama.cpp-src -B /opt/llama.cpp-src/build -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /opt/llama.cpp-src/build -j "$(nproc)" --target llama-quantize llama-simple llama-completion llama-tokenize academia-complete \
 && mkdir -p /opt/llama.cpp \
 && cp /opt/llama.cpp-src/convert_hf_to_gguf.py /opt/llama.cpp/ \
 && cp -r /opt/llama.cpp-src/gguf-py /opt/llama.cpp/gguf-py \
 && cp -r /opt/llama.cpp-src/conversion /opt/llama.cpp/conversion \
 && for b in llama-quantize llama-simple llama-completion llama-tokenize academia-complete; do \
      if [ -x /opt/llama.cpp-src/build/bin/$b ]; then cp /opt/llama.cpp-src/build/bin/$b /usr/local/bin/; fi; done \
 && /opt/academia/venv/bin/pip install --no-cache-dir --no-deps /opt/llama.cpp/gguf-py \
 && bash -c '. /opt/intel/oneapi/setvars.sh --force >/dev/null \
      && cmake -S /opt/llama.cpp-src -B /opt/llama.cpp-src/build-sycl -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL \
           -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=OFF -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
           -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
           -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release \
      && cmake --build /opt/llama.cpp-src/build-sycl -j "$(nproc)" --target academia-complete' \
 && install -s -m 0755 /opt/llama.cpp-src/build-sycl/bin/academia-complete /usr/local/bin/academia-complete-sycl \
 && rm -rf /opt/llama.cpp-src

# The build tools go; the image keeps what academia runs.
RUN apt-get purge -y git cmake g++ make software-properties-common gpg-agent curl $(dpkg-query -W -f '${Package}\n' 'intel-oneapi-*') \
 && apt-get autoremove -y --purge \
 && rm -rf /opt/intel /etc/apt/sources.list.d/oneAPI.list /usr/share/keyrings/oneapi-archive-keyring.gpg \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /tmp/* /root/.cache \
 && mkdir -p /work && chmod 1777 /work

# What academia serves for drome, its template and its skill, apart from its own code (FS-59).
COPY specs/drome /opt/academia/served
COPY src /opt/academia/src
COPY bin/academia /usr/local/bin/academia
WORKDIR /work
