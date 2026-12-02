# 注意力与随机组合的语义转换

参数形状可以核对矩阵和状态覆盖，注意力归一化、门槽、随机掩码及操作位置还需依据实际模块结构确定。转换检查在状态提交前读取这些配置，再将查询、归一化与激活的实际数值连接到共享组合。

## 深度注意力的查询与键 {#depth}

map_depth_attention 将来源 SeZM DepthAttnRes 映射到 DepthAttentionResidual。两端 channels、input_dependent 和键归一化 epsilon 先匹配，再由 session.scalar_norm 登记实际标量 RMS 状态。

$$
 \alpha_{ik}=\operatorname{softmax}_k\!\left(q_i^{\mathsf T}\operatorname{Norm}(s(x_i^{(k)}))\right),
 \qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}.
$$

输入相关查询将来源 query_proj.weight 从 `(I,O)` 转置到目标标准线性的 `(O,I)`，偏置按实际存在性匹配。固定查询将 adamw_pseudo_query 映射为 pseudo_query。convert_depth_attention 组织覆盖及提交，输入历史状态和 scalar_extractor 由运行时接口提供，见[深度注意力](../primitives/scatter.md#attention)。

```python
import torch
from deepmd.pt.model.descriptor.sezm_nn.attn_res import DepthAttnRes
from equitorch.nn.attention import DepthAttentionResidual
from equitorch.convert.modules.attention import convert_depth_attention
from equitorch.convert.base.verification import compare_tensor

source = DepthAttnRes(
    channels=3,input_dependent=False,dtype=torch.float64,trainable=True,
).cpu()
with torch.no_grad():
    source.adamw_pseudo_query.copy_(torch.tensor([.2,-.4,.7]))
target = DepthAttentionResidual(3,input_dependent=False,dtype=torch.float64)
conversion = convert_depth_attention(source,target)
history = [torch.randn(4,4,3,dtype=torch.float64) for _ in range(3)]
scalar = lambda value: value[:,0,:]
metric = compare_tensor(
    source(sources=history,scalar_extractor=scalar),
    target(history,scalar_extractor=scalar),
    representation_axes=(-2,),atol=1e-12,rtol=1e-10,
)
assert conversion.complete
```

示例的四个分量按 l=0 与 l=1 排列，零阶提取提供不变查询和键，三个通道独立于表示轴。参考包和目标张量在同一设备上求值。

## 标量分支的结构与随机位置 {#scalar}

check_scalar_dropout 读取分支内非零 p 的 Torch dropout，比较子模块相对名、类型、概率及 inplace。check_scalar_feed_forward 要求两端按 linear_1、act、dropout、linear_2 组成两仿射网络。

check_scalar_gated_product 对来源 GatedSwiGLUGridMLP 或共享 ScalarGatedProduct 核对实际成员序列

$$
 y=W_2\operatorname{Dropout}\!\left[(W_Lx)\odot\sigma(W_gc+b_g)\odot(W_Rx)\right].
$$

检查器递归比较标量 LayerNorm 配置、专家矩阵执行方式、SwiGLU/PairProduct 及实际子分支结构，再核对相应 dropout 位置。数学位置由 slot 表示，转换器根据父模块的操作结构选择该槽。

这些函数登记或核对数学状态，随机样本的逐次等价通过相同随机状态的实际前向验证。运行掩码及对称性行为见[随机正则](../nn/regularization.md)。

## EquiformerV2 的有效非线性分支 {#ev2}

check_ev2_activation_policy 按实际分支优先级检查 attention 或 ffn。FFN 启用 use_grid_mlp 时采用网格 MLP；其余情况 use_gate_act 选择门，随后 use_sep_s2_act 决定网格与独立标量的组合。

| 有效分支 | 核对内容 |
|---|---|
| grid_mlp | 网格标量网络，启用分离标量时还检查 scalar_mlp |
| gate | 标量/门激活及 expand_index 对应的 degree 路由 |
| grid/separable_grid | 逐点激活与 scalar_mode，分离标量采用 replace |
| attention 附加检查 | use_s2_act_attn、alpha_norm 和 SmoothLeakyReLU 的斜率/尺度 |

检查以实际消费的分支为依据。门索引按 degree 展开并与来源张量逐项比较，固定网格矩阵由对应网格映射登记。

## EquiformerV3 的激活和 softmax {#ev3}

check_ev3_activation_policy 根据目标组合核对纯球面门、门控网格乘积或球面网格激活。网格分支的 scalar_mode 由 slot 决定为 None、replace 或 add，同时核对 scalar_first 对应的标量/网格执行次序。

check_ev3_attention_stochastic 进一步比较注意力 epsilon、exp_dropout、softcap、标量激活与三处 dropout。目标 softmax 要求 epsilon_mode=add、detach_max=True、maximum=all。

| 数学位置 | 实际来源字段 |
|---|---|
| 点积前标量特征 | alpha_dropout |
| 指数值到分组求和前 | attn_softmax.dropout |
| softmax 后注意力权重 | attn_weights_dropout |

上述位置决定训练中的随机作用及分母，参数状态与操作树共同核对。归一化的公式与 epsilon 坐标见[分组 softmax](../primitives/scatter.md)。

## 图路径与等变分量掩码 {#masks}

check_regularization 首先比较来源 drop_prob 与目标 probability，None 分支按零概率处理，任一端为空时在概率匹配后返回。两端均存在时，path 的剩余检查为目标 GraphDropPath 类型，all/degree 进入等变掩码配置检查。

| kind | 目标与掩码结构 |
|---|---|
| path | GraphDropPath 的图共享路径掩码 |
| all | 一个掩码槽覆盖全部分量，drop_graph 决定 graph 或 node 采样 |
| degree | 每个 degree 一个槽，节点采样，来源 expand_index 与目标 component_mask_indices 相同 |

两端均存在的 all/degree 配置要求目标无额外特征组轴，并核对表中的采样域、槽数和分量索引。convert_regularization 对实际参数为空的正则模块组织完整会话，来源 expand_index 在路由核对后按固定状态分类。模型的 train/eval 模式和已实现掩码的变换律在运行时按模块契约应用。

## 数值范围与报告 {#verification}

这些检查器使用来源实际配置与模块结构，ConversionError 携带其所属会话报告。参数转换与随机语义检查构成同一个规划过程，整体数值范围由 VerificationReport 记录。共享模块的实现和可重放掩码见[正则接口](../nn/regularization.md#replay)，转换流程见[状态提交](index.md#planning)。

## API {#api}

::: equitorch.convert.modules.attention.map_depth_attention
::: equitorch.convert.modules.attention.convert_depth_attention
::: equitorch.convert.modules.regularization.check_scalar_dropout
::: equitorch.convert.modules.regularization.check_scalar_gated_product
::: equitorch.convert.modules.regularization.check_scalar_feed_forward
::: equitorch.convert.modules.regularization.check_ev2_activation_policy
::: equitorch.convert.modules.regularization.check_ev3_activation_policy
::: equitorch.convert.modules.regularization.check_ev3_attention_stochastic
::: equitorch.convert.modules.regularization.check_regularization
::: equitorch.convert.modules.regularization.convert_regularization
