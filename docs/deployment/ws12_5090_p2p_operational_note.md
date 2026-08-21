# ws-1/ws-2 RTX 5090 peer path

The hosts expose two RTX 5090 devices with PCIe `PHB` topology. The NVIDIA
open kernel package includes `nvidia-peermem.ko`, but on the current kernels
`sudo modprobe nvidia-peermem` returns `Invalid argument`; the module is not
loaded. This is a driver/module integration failure, not evidence that the
peer path should be disabled.

Deployment authorities therefore must not include
`--disable-custom-all-reduce`. They set `NCCL_P2P_LEVEL=PHB` and leave NCCL
and vLLM custom reduction enabled. Any TP comparison is invalid until a
fresh process-start receipt records the active reduction path and a CUDA/NCCL
peer probe after the module issue is resolved.
