# Stage 1: Build Go controller binary with CGo + ONNX Runtime
FROM golang:1.25-bookworm AS builder

ARG ORT_VERSION=1.31.0
ARG ORT_WHL_URL=https://files.pythonhosted.org/packages/6c/44/1e9e762b95b7da0a8424913a1ed7c38cdaf88624a3c41ddba24ebac88bc9/onnxruntime-1.31.0-cp312-cp312-manylinux_2_28_x86_64.whl

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates unzip && \
    curl -fsSL "${ORT_WHL_URL}" -o /tmp/ort.whl && \
    unzip -j /tmp/ort.whl "onnxruntime/capi/libonnxruntime.so*" -d /usr/local/lib/ && \
    ln -sf /usr/local/lib/libonnxruntime.so.${ORT_VERSION} /usr/local/lib/libonnxruntime.so && \
    ldconfig && \
    rm -rf /tmp/ort.whl /var/lib/apt/lists/*

WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=1 GOOS=linux GOARCH=amd64 go build -o /smart-hpa-controller ./cmd/controller

# Stage 2: Minimal production runtime image (glibc compatible)
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/libonnxruntime.so* /usr/local/lib/
RUN ldconfig

COPY --from=builder /smart-hpa-controller /usr/local/bin/smart-hpa-controller
COPY models/model.onnx /app/models/model.onnx

ENV ONNXRUNTIME_LIB_PATH=/usr/local/lib/libonnxruntime.so.1.31.0

ENTRYPOINT ["/usr/local/bin/smart-hpa-controller"]
