@echo off
set BINPATH=C:\llama-server
set MODEL=E:\LMStudioModels\lmstudio-community\Qwen3-VL-8B-Instruct-GGUF\Qwen3-VL-8B-Instruct-Q4_K_M.gguf
set MMPROJ=E:\LMStudioModels\lmstudio-community\Qwen3-VL-8B-Instruct-GGUF\mmproj-Qwen3-VL-8B-Instruct-F16.gguf

cd /d %BINPATH%
llama-server.exe --model "%MODEL%" --mmproj "%MMPROJ%" --port 8080 --n-gpu-layers 99 --ctx-size 8192 --flash-attn on
