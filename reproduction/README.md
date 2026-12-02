# QuaRot Docker 环境

服务器：synapx@10.64.4.6。仓库：/home/synapx/work/kaidiguo/QuaRot。
容器：quarot-run。已保存镜像：quarot:torch2.2.1-cu121。

## 使用

在服务器执行 ./reproduction/start_container.sh 启动（或重建）容器；
执行 ./reproduction/enter.sh 进入。容器内工作目录 /workspace/QuaRot。
Python 环境 /home/quarot/venv，CUDA 编译工具链 /opt/cuda-12.1。

容器内验证：

```bash
python reproduction/smoke_test.py
python benchmarks/qlinear_benchmark.py --bsz 1 --seq_len 2048 --layer_type down_proj
python fake_quant/main.py --help
```

完整 LLaMA-2-7B PPL 评测：先使用有模型访问权限的账号执行 huggingface-cli login，
再执行 bash reproduction/run_ppl.sh。会下载模型和 WikiText-2。
这次尚未运行预训练 LLaMA-2-7B 的完整 PPL；没有发现对应模型缓存或 HF 登录凭据。

## 环境及修复

Python 3.10，PyTorch 2.2.1+cu121，CUDA Toolkit 12.1.105，Transformers 4.38.0。
PEFT 固定为 0.8.2 以兼容旧版 Hugging Face Hub。其余依赖见 environment.lock.txt；依赖检查通过。
由于服务器直连 GitHub 超时，三项子模块采用官方 codeload 的仓库固定提交归档。
提交号及归档 SHA256 见 dependency-sources.json。Git 本地配置将这些子模块 update 设为 none，避免 CMake 联网重拉。
后续要恢复普通子模块更新，需要先按标准 Git 子模块方式补全仓库，并撤销相应本地 update=none 配置。
未更改 .gitmodules，也未改动算法主体。

修复了 Transformers 4.38 的 cache_position 在 GPTQ / 逐层 PPL 中没有透传的问题：
fake_quant/gptq_utils.py、fake_quant/eval_utils.py、e2e/checkpoint_utils/gptq_utils.py。
具体补丁见 transformers-cache-position.patch。fake_quant GPTQ 和 PPL 已由小型模型验证；e2e checkpoint 尚未做整模型导出验证。

旧版 lm-eval 导入时会联网获取 exact_match。已缓存 Hugging Face 官方指标脚本，
保存镜像设置 HF_EVALUATE_OFFLINE=1，避免导入联网阻塞；这不禁止模型或 datasets 下载。
如需下载其他 evaluate 指标，可显式设置 HF_EVALUATE_OFFLINE=0。
指标来源：https://raw.githubusercontent.com/huggingface/evaluate/main/metrics/exact_match/exact_match.py。

## 验证范围和结果

logs/smoke-result.json：Hadamard 往返误差、INT4 GEMM 精确性、两层随机 LLaMA 的旋转、GPTQ、A4/KV4 前向及 PPL。
旋转比较基线位于仓库已有的 embedding 居中和 norm 融合之后。
随机模型及合成数据上的 PPL 仅用于验证程序可执行，不能作为论文准确率结果。

logs/qlinear-benchmark.log：原仓库线性层测速，batch=1、seq_len=2048，三个下投影尺寸。
此为单层测试，不能当作整模型加速结果。

所有安装、编译、检查和运行日志位于 reproduction/logs/。
