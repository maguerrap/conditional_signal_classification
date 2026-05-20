import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float, Int, PRNGKeyArray

def channel_shuffle(x, groups=2):
    C, H, W = x.shape
    channels_per_group = C // groups
    x = x.reshape(groups, channels_per_group, H, W)
    x = jnp.transpose(x, (1, 0, 2, 3))
    x = x.reshape(C, H, W)
    return x

class ShuffleNetV2Block(eqx.Module):
    stride: int
    branch1_dw: eqx.nn.Conv2d
    branch1_norm1: eqx.nn.GroupNorm
    branch1_1x1: eqx.nn.Conv2d
    branch1_norm2: eqx.nn.GroupNorm

    branch2_1x1_in: eqx.nn.Conv2d
    branch2_norm_in: eqx.nn.GroupNorm
    branch2_dw: eqx.nn.Conv2d
    branch2_norm_dw: eqx.nn.GroupNorm
    branch2_1x1_out: eqx.nn.Conv2d
    branch2_norm_out: eqx.nn.GroupNorm

    def __init__(self, in_channels, out_channels, stride, key):
        self.stride = stride
        keys = jax.random.split(key, 5)
        
        branch_features = out_channels // 2
        
        if self.stride > 1:
            self.branch1_dw = eqx.nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, use_bias=False, key=keys[0])
            self.branch1_norm1 = eqx.nn.GroupNorm(1, in_channels)
            self.branch1_1x1 = eqx.nn.Conv2d(in_channels, branch_features, kernel_size=1, stride=1, padding=0, use_bias=False, key=keys[1])
            self.branch1_norm2 = eqx.nn.GroupNorm(1, branch_features)
        else:
            self.branch1_dw = None
            self.branch1_norm1 = None
            self.branch1_1x1 = None
            self.branch1_norm2 = None
            
        in_c_branch2 = in_channels if stride > 1 else branch_features
        self.branch2_1x1_in = eqx.nn.Conv2d(in_c_branch2, branch_features, kernel_size=1, stride=1, padding=0, use_bias=False, key=keys[2])
        self.branch2_norm_in = eqx.nn.GroupNorm(1, in_c_branch2)

        self.branch2_dw = eqx.nn.Conv2d(branch_features, branch_features, kernel_size=3, stride=stride, padding=1, groups=branch_features, use_bias=False, key=keys[3])
        self.branch2_norm_dw = eqx.nn.GroupNorm(1, branch_features)

        self.branch2_1x1_out = eqx.nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, use_bias=False, key=keys[4])
        self.branch2_norm_out = eqx.nn.GroupNorm(1, branch_features)

    def __call__(self, x):
        if self.stride == 1:
            c = x.shape[0] // 2
            x1, x2 = x[:c, :, :], x[c:, :, :]
            out1 = x1
            
            out2 = self.branch2_1x1_in(x2)
            out2 = self.branch2_norm_in(out2)
            out2 = jax.nn.relu(out2)

            out2 = self.branch2_dw(out2)
            out2 = self.branch2_norm_dw(out2)
            
            out2 = self.branch2_1x1_out(out2)
            out2 = self.branch2_norm_out(out2)
            out2 = jax.nn.relu(out2)
        else:
            out1 = self.branch1_dw(x)
            out1 = self.branch1_norm1(out1)
            out1 = self.branch1_1x1(out1)
            out1 = self.branch1_norm2(out1)
            out1 = jax.nn.relu(out1)
            
            out2 = self.branch2_1x1_in(x)
            out2 = self.branch2_norm_in(out2)
            out2 = jax.nn.relu(out2)

            out2 = self.branch2_dw(out2)
            out2 = self.branch2_norm_dw(out2)
            
            out2 = self.branch2_1x1_out(out2)
            out2 = self.branch2_norm_out(out2)
            out2 = jax.nn.relu(out2)
            
        out = jnp.concatenate((out1, out2), axis=0)
        return channel_shuffle(out)

class ShuffleNetV2(eqx.Module):
    conv1: eqx.nn.Conv2d
    norm1: eqx.nn.GroupNorm

    pool1: eqx.nn.MaxPool2d

    stage2: list
    stage3: list
    stage4: list

    conv5: eqx.nn.Conv2d
    norm2: eqx.nn.GroupNorm
    fc: eqx.nn.Linear
    dropout: eqx.nn.Dropout
    
    def __init__(self, key):
        keys = jax.random.split(key, 20)
        
        self.conv1 = eqx.nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, use_bias=False, key=keys[0])
        self.norm1 = eqx.nn.GroupNorm(1, 24)
        self.pool1 = eqx.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.stage2 = [
            ShuffleNetV2Block(24, 48, stride=2, key=keys[1]),
            ShuffleNetV2Block(48, 48, stride=1, key=keys[2]),
        ]
        
        self.stage3 = [
            ShuffleNetV2Block(48, 96, stride=2, key=keys[3]),
            ShuffleNetV2Block(96, 96, stride=1, key=keys[4]),
        ]
        
        self.stage4 = [
            ShuffleNetV2Block(96, 192, stride=2, key=keys[5]),
            ShuffleNetV2Block(192, 192, stride=1, key=keys[6]),
        ]
        
        self.conv5 = eqx.nn.Conv2d(192, 512, kernel_size=1, stride=1, padding=0, use_bias=False, key=keys[7])
        self.norm2 = eqx.nn.GroupNorm(1, 512)
        self.fc = eqx.nn.Linear(512, 15, key=keys[8])
        self.dropout = eqx.nn.Dropout(0.5)

    def __call__(self, x: Float[Array, "1 500 500"], enable_dropout: bool=False, key: PRNGKeyArray | None=None) -> Float[Array, "15"]:
        x = jax.nn.relu(self.norm1(self.conv1(x)))
        x = self.pool1(x)
        
        for block in self.stage2:
            x = block(x)
        for block in self.stage3:
            x = block(x)
        for block in self.stage4:
            x = block(x)
            
        x = jax.nn.relu(self.norm2(self.conv5(x)))
        x = jnp.mean(x, axis=(1, 2))
        x = self.dropout(x, inference=not enable_dropout, key=key)
        x = self.fc(x)
        return jax.nn.log_softmax(x)

def cross_entropy(y: Int[Array, " batch"], pred_y: Float[Array, "batch 15"]) -> Float[Array, ""]:
    pred_y = jnp.take_along_axis(pred_y, jnp.expand_dims(y, 1), axis=1)
    return -jnp.mean(pred_y)

def loss(model: eqx.Module, x: Float[Array, "batch 1 500 500"], y: Int[Array, " batch"], key: PRNGKeyArray | None=None, enable_dropout: bool=False) -> Float[Array, ""]:
    keys = jax.random.split(key, x.shape[0])
    pred_y = jax.vmap(model, in_axes=(0, None, 0))(x, enable_dropout, keys)
    return cross_entropy(y, pred_y)

@eqx.filter_jit
def evaluate_step(model: eqx.Module, x: Float[Array, "batch 1 500 500"], y: Int[Array, " batch"], key: PRNGKeyArray | None=None):
    batch_loss = loss(model, x, y, key, False)
    keys = jax.random.split(key, x.shape[0])
    logits = jax.vmap(model, in_axes=(0, None, 0))(x, False, keys)
    preds = jnp.argmax(logits, axis=1)
    batch_accuracy = jnp.mean(preds == y)
    return batch_loss, batch_accuracy
