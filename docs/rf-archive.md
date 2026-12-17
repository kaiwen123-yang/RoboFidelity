# D54 原始记录与离线核验

[原始记录发布页](https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-go2-20261217)指向 [ed6dd09](https://github.com/kaiwen123-yang/RoboFidelity/commit/ed6dd0941d713d0c3b6cce91a88126733e3f1576)。这三份文件提供七次 12 轮训练、八个新起点的 64 次首轮训练和八组 Newton 同状态试验。普通读者可以只用仓库的精简 JSON 和 CSV，不需要重新下载原始数组。后续历史权重外评单独保存，不包含在本发布内。

| 文件 | 字节 | 成员 | SHA-256 |
|---|---:|---:|---|
| go2-12-updates.tar.zst | 39,724,806 | 42 | f5f1c6b2a6f570ec0a18230482c7569681d145f9ce1c824c9c4ef5a7876e9a72 |
| first8.tar.zst | 348,260,572 | 320 | 23d57b3a98aed6610f856a145a68ad34e904e454b500f32b08bc4eb20c3d54a5 |
| newton-raw.tar.zst | 179,635,390 | 8 | 38dc296e0f43f5bf97f1c65c841dc5d3077236d350ff7972cb5c23aa6501de8a |

逐项核对 D54、本机和发布 API 三处摘要，另检查压缩包的文件目录。每个训练目录保留 start.json、progress.jsonl、result.json、first_update.npz 和检查点。沿用的 passed=false 与新入口 status=trained 的含义不同。检查完成情况使用实际的更新和采样时钟、身份、结果文件、权重及探针的摘要。旧式检查点不包含可在任意物理子步恢复的完整快照。

## 怎样核验

以下命令使用 Linux、仓库根目录和当前版本的匹配依赖。服务器实测 Python 3.12.3、NumPy 2.3.2、Torch 2.8.0+cu128。4.0.0 组用于训练、CPU 干预和外评，4.2.0 组只用于 GPU 容差及拆批测试。两个组的 MuJoCo Core 与 MJWarp 的版本相互匹配，Warp 1.20.0。各自单独安装，避免混用。图执行与 CPU 谓词不同，不能用 CPU 的小数位解释 GPU 的每个输出。

~~~bash
python -B tools/check.py
python -B -m unittest discover -s tests -v
~~~

需要完整归档时按上表核对文件，并将每份解压到新目录。以下示例假设压缩包在环境变量 ARCHIVES 指定的目录。第一个试验需要 PyTorch 与 NumPy。第二个试验需要 NumPy。重做换席还需要原[模型和冻结分析输入](reproduce.md)。

~~~bash
set -eu
export CUDA_VISIBLE_DEVICES=-1 CODEX_HOOK=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=$(mktemp -d)
mkdir "$base/anchor" "$base/first8"
tar --zstd -xf "$ARCHIVES/go2-12-updates.tar.zst" -C "$base/anchor"
tar --zstd -xf "$ARCHIVES/first8.tar.zst" -C "$base/first8"
python -B tools/rf_train_compare.py "$base/anchor" --output "$base/anchor.json"
python -B tools/rf_train_compare.py "$base/first8" --output "$base/first8.json"
tar --zstd -xf "$ARCHIVES/newton-raw.tar.zst" -C "$base"
cp data/rf_tolerance/d54/*.json "$base/tol/"
python -B tools/rf_tolerance_summary.py --raw-dir "$base/tol"
python -B tools/rf_swap_newton.py --root "$base/tol" --mode coupled --low N6 --jobs 3 --out "$base/check.json"
~~~

保留重算时所用 CPU 与数学库版本。跨平台时优先核对身份和整数计数，对连续量记录绝对及相对差。大量近零收益不宜只核对一个平均数。[原版及定序对照](rf-train.md) · [多起点](rf-first8.md) · [Newton 配对](rf-tolerance.md) · [有符号选择](rf-swap-newton.md) · [GPU 计时](rf-gpu.md)
