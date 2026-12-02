# 图模型

当模型需要分支、残差连接、多个输入、多个输出或共享层时，使用 `GraphBuilder`。
在图模型中，一个节点代表一个模型输入或一次层调用。
一个节点可以使用一个或多个先前节点的张量。

## 构建图模型

1. 创建一个 `GraphBuilder`。
2. 为每个模型输入调用 `input`，并传入一个 `Shape`。
3. 调用 `add`，并传入一个层及其读取的节点 ID。
4. 调用 `build`，按模型返回张量的顺序传入输出节点 ID。

`input` 和 `add` 都返回一个 `NodeId`。
向构建器传入节点 ID，向模型传入张量。
`build` 检查节点连接和层的形状，然后返回一个 `Graph`。
每个节点都必须参与生成至少一个输出，或本身作为输出。

每个输入张量的第 0 轴表示样本数。
对于表格数据，使用形状 `[样本数, 特征数]`。

## 训练和预测

1. 调用 `compile`，并传入优化器和损失函数。
2. 调用 `fit`，并传入输入张量、目标张量和训练轮数。
3. 调用 `predict`，并传入输入张量。

按调用 `input` 的顺序，为每个输入传入一个张量。
按 `build` 中节点 ID 的顺序，为每个输出传入一个目标张量。
在同一次 `fit` 调用中，所有输入张量和目标张量的样本数必须相同。
使用均方误差时，使每个目标张量的形状与对应的预测张量一致。

`fit` 返回一个 `History`，其中每轮训练对应一个损失值。
`predict` 按 `build` 指定的输出顺序返回一个 `Vec<Tensor>`。
如果只有一个输出，用 `predictions[0]` 取出对应的张量。
可以在调用 `compile` 前调用 `predict`。

## 训练带残差连接的模型

输入张量包含 4 个样本，每个样本有 8 个特征。
第一个 `Dense` 层为每个样本输出 8 个值。
残差连接将输入张量直接传给 `Add`。
`Add` 将输入张量与第一个 `Dense` 层的输出逐元素相加。
第二个 `Dense` 层根据求和结果为每个样本输出 2 个值。
示例检查训练是否降低损失，以及预测张量的形状是否为 `[4, 2]`。

示例源码位于 `guide/examples/nn_graph.rs`。

```rust
use ndarray::Array;
use rustyml::prelude::neural_network::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Array::ones((4, 8)).into_dyn();
    let y = Array::ones((4, 2)).into_dyn();

    let mut builder = GraphBuilder::new();
    let input = builder.input(Shape::known(x.shape()));
    let hidden = builder.add(
        Dense::new(8, Activation::ReLU)?.with_random_state(7),
        &[input],
    );
    let sum = builder.add(Add::new(), &[input, hidden]);
    let output = builder.add(
        Dense::new(2, Activation::Linear)?.with_random_state(8),
        &[sum],
    );
    let mut model = builder.build(&[output])?;

    model.compile(SGD::new(0.01, 0.0, false, 0.0)?, MeanSquaredError::new());
    let initial_loss = model.evaluate(&[&x], &[&y])?;
    let history = model.fit(&[&x], &[&y], 10)?;
    let final_loss = model.evaluate(&[&x], &[&y])?;
    let predictions = model.predict(&[&x])?;

    assert!(final_loss < initial_loss);
    assert_eq!(predictions[0].shape(), &[4, 2]);
    println!("epochs: {}", history.loss().len());
    println!("loss decreased: {}", final_loss < initial_loss);
    println!("prediction shape: {:?}", predictions[0].shape());
    Ok(())
}
```

程序输出如下。

```text
epochs: 10
loss decreased: true
prediction shape: [4, 2]
```

## 使用多个输入、多个输出和共享层

如果模型有多个输入，为每个输入调用一次 `input`。
如果模型有多个输出，将所有输出节点 ID 放在同一个切片中传给 `build`。
调用 `compile`，为所有输出设置同一个损失函数。
如果输出需要不同的损失函数，调用 `compile_many`，并传入优化器和每个输出对应的装箱 `Loss`。
按输出顺序排列损失函数。

要共享一个层，调用一次 `layer` 来获取其 `LayerId`。
为每个使用该层的节点调用 `apply`，并传入同一个 `LayerId`。
每次调用 `apply` 都会返回不同的 `NodeId`。
这些节点使用同一组层权重。

## 检查错误

如果 `build` 报告某个节点无法到达任何输出，将该节点连到一个输出或移除该节点。
如果 `build` 报告 `Add` 的形状不兼容，检查两个分支的形状。
`Add` 支持在样本轴之后的轴上广播。
`Add` 要求各输入的样本数相同。
如果 `fit` 报告张量数量错误，检查传入的张量切片是否与模型的输入和输出对应。
