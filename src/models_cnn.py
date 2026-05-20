import jax
import jax.numpy as jnp
import equinox as eqx
import optax
from typing import Callable
from jaxtyping import Array, Float, Int, PRNGKeyArray

class CNN(eqx.Module):
    conv1: eqx.nn.Conv2d
    norm1: eqx.nn.GroupNorm
    pool1: eqx.nn.MaxPool2d
    conv2: eqx.nn.Conv2d
    norm2: eqx.nn.GroupNorm
    pool2: eqx.nn.MaxPool2d
    conv3: eqx.nn.Conv2d
    norm3: eqx.nn.GroupNorm
    pool3: eqx.nn.MaxPool2d
    conv4: eqx.nn.Conv2d
    norm4: eqx.nn.GroupNorm
    pool4: eqx.nn.MaxPool2d
    global_avg_pool: Callable[[Float[Array, "batch 64 H W"]],
                                Float[Array, "batch 64"]]
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    fc3: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(self, key: PRNGKeyArray):
        k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
        self.conv1 = eqx.nn.Conv2d(1, 20, kernel_size=3, padding=1, key=k1)
        self.norm1 = eqx.nn.GroupNorm(4, 20)
        self.pool1 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = eqx.nn.Conv2d(20, 40, kernel_size=3, padding=1, key=k2)
        self.norm2 = eqx.nn.GroupNorm(4, 40)
        self.pool2 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = eqx.nn.Conv2d(40, 80, kernel_size=3, padding=1, key=k3)
        self.norm3 = eqx.nn.GroupNorm(4, 80)
        self.pool3 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv4 = eqx.nn.Conv2d(80, 160, kernel_size=3, padding=1, key=k4)
        self.norm4 = eqx.nn.GroupNorm(4, 160)
        self.pool4 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)

        self.global_avg_pool = lambda x: jnp.mean(x, axis=(1, 2))

        self.fc1 = eqx.nn.Linear(160, 80, key=k5)
        self.fc2 = eqx.nn.Linear(80, 40, key=k6)
        self.fc3 = eqx.nn.Linear(40, 15, key=k7)
        self.dropout = eqx.nn.Dropout(0.5)

    def __call__(self, x: Float[Array, "1 500 500"],
                 enable_dropout: bool=False,
                 key: PRNGKeyArray | None=None) -> Float[Array, "15"]:
        x = self.conv1(x)
        x = self.norm1(x)
        x = jax.nn.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = jax.nn.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.norm3(x)
        x = jax.nn.relu(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = self.norm4(x)
        x = jax.nn.relu(x)
        x = self.pool4(x)

        x = self.global_avg_pool(x)
        x = self.fc1(x)
        x = jax.nn.relu(x)
        x = self.fc2(x)
        x = jax.nn.relu(x)
        x = self.dropout(x, inference=not enable_dropout, key=key)
        x = self.fc3(x)
        x = jax.nn.log_softmax(x)
        return x


def cross_entropy(y: Int[Array, "batch"], pred_y: Float[Array, "batch 15"]) -> Float[Array, ""]:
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
