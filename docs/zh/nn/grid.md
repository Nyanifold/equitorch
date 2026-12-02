# 网格非线性与多项式网络组合

在固定[球面与 SO(3) 网格投影原语](../primitives/grid.md)之上，本页模块连接特征组、坐标架通道投影、点态非线性和二次多项式网格网络。

## 通道映射、特征组与坐标架 {#axes}

`FocusFrameProjection` 将网格矩阵与特征组轴连接。设球面系数宽度为 $D$，输入为 `(...,D,F,K*C)`，投影后为 `(...,G,F,C)`，其中 $G$ 是底层 `grid_size`，可包含函数副本。S² 的 $K=1$，SO(3) 的 $K$ 来自坐标架布局。

构造器声明 $F,C$ 及可选 `channel_widths`，调用 `to_grid` 或 `from_grid` 时通过 `channels=` 显式选择已声明宽度。该组合只调整规则轴并调用固定矩阵，保留各特征组独立计算。网格组合可用[逐角阶线性](linears.md#degree-channel)在投影前后混合系数通道。

## 从网格操作组成非线性 {#activation}

`SphericalGridActivation` 组合

$$
 y=B\phi(Ax).
$$

输入为 `(...,D,C_in)`，网格操作可改变通道，输出为 `(...,D,C_out)`。通常在每个点独立应用相同标量通道函数。可选独立标量分支接受 `(...,mu_0,C_scalar)`，其激活输出须匹配最终标量段及输出通道，`scalar_mode` 选择替换或相加。

`scalar_first` 指定两个分支的运算顺序，`checkpoint` 选择 none、grid 或 all 重计算策略。`add_dropout` 在声明分支上添加随机失活，并保留共享激活模块的共享关系。有限网格下的非多项式操作须核对[求积与对称性边界](../primitives/grid.md#quadrature)。

`GatedSphericalGridActivation` 消费值 `(...,D,2C)` 与标量 `(...,1,3C)`。值分两半形成网格乘积，标量的前 $2C$ 个通道进入 SwiGLU，后 $C$ 个生成 Sigmoid 门

$$
 u=B[(Ax_A)\odot(Ax_B)],\qquad
 y=\operatorname{Gate}(u,\sigma(g))+\operatorname{Lift}_0[\operatorname{SiLU}(s_A)\odot s_B].
$$

输出为 `(...,D,C)`。该组合与通用投影激活用于 Equiformer、UMA 等网络声明的网格分支，其门和标量只消费相应不变输入。

## 二次多项式网格网络 {#polynomial}

`PolynomialGridNetwork` 要求从零至 $L$ 每阶一个副本，接收带显式特征组的球面或 SO(3) 投影。标量路由读取 $l=0,k=0$，全部系数同时参与通道线性和二次网格乘积。

| 模式 | 输入 | 输出 |
|---|---|---|
| `self` | `(...,D,F,2*K*C)`，按末轴均分两个操作数 | `(...,D,F,K*C)` |
| `cross` | 同形 query/context `(...,D,F,K*C)` | 同形 |
| `cross, expand_frames=True` | 同形 query/context `(...,D,F,C)` | 同形，内部展开后再缩并坐标架 |

`operation="product"` 直接合成两操作数并相乘。`"mlp"` 先以无偏置通道线性生成宽度 $2C$ 的两操作数，再投影乘积并线性收回 $C$。`self/mlp` 的两投影共同消费拼接输入，`cross/mlp` 分别消费 query 与 context。

`operation="branch"` 生成 `branches` 份宽度 $C$ 的乘积，使用两个操作数的平凡标量生成 softmax 分支权重，在网格域加权求和后分析和输出投影。各 operation 的系数结果都由标量生成的 Sigmoid 门调制，并向零阶、零坐标架槽加入标量 SwiGLU 分支。

`residual_scale` 接受可转换为单个实数的初值，生成 `(F,output_channels)` 独立参数，乘到输出全部表示分量。该网络按标量门参数的 dtype 计算，返回时恢复 query 的 dtype，表达 SeZM 的多项式函数空间分支。

## API {#api}

::: equitorch.nn.grid.FocusFrameProjection
::: equitorch.nn.SphericalGridActivation
::: equitorch.nn.grid.GatedSphericalGridActivation
::: equitorch.nn.PolynomialGridNetwork
