import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float, Int, PRNGKeyArray
from typing import Callable
from models.shufflenet import ShuffleNetV2Block, channel_shuffle

class FiLMConditioningNetwork(eqx.Module):
    """Processes the known turbulent beam to extract a turbulence embedding."""
    conv1: eqx.nn.Conv2d
    pool1: eqx.nn.MaxPool2d
    conv2: eqx.nn.Conv2d
    pool2: eqx.nn.MaxPool2d
    conv3: eqx.nn.Conv2d
    pool3: eqx.nn.MaxPool2d
    conv4: eqx.nn.Conv2d
    pool4: eqx.nn.MaxPool2d
    fc: eqx.nn.Linear

    def __init__(self, key: PRNGKeyArray):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        self.conv1 = eqx.nn.Conv2d(1, 16, kernel_size=3, padding=1, key=k1)
        self.pool1 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = eqx.nn.Conv2d(16, 32, kernel_size=3, padding=1, key=k2)
        self.pool2 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = eqx.nn.Conv2d(32, 64, kernel_size=3, padding=1, key=k3)
        self.pool3 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = eqx.nn.Conv2d(64, 128, kernel_size=3, padding=1, key=k4)
        self.pool4 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = eqx.nn.Linear(128, 128, key=k5)

    def __call__(self, x_cond: Float[Array, "1 500 500"]) -> Float[Array, "128"]:
        x = jax.nn.relu(self.pool1(self.conv1(x_cond)))
        x = jax.nn.relu(self.pool2(self.conv2(x)))
        x = jax.nn.relu(self.pool3(self.conv3(x)))
        x = jax.nn.relu(self.pool4(self.conv4(x)))
        x = jnp.mean(x, axis=(1, 2))  
        x = self.fc(x)
        return x

class FiLM_CNN(eqx.Module):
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
    
    cond_net: FiLMConditioningNetwork
    
    film_gen1: eqx.nn.Linear
    film_gen2: eqx.nn.Linear
    film_gen3: eqx.nn.Linear
    film_gen4: eqx.nn.Linear

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    fc3: eqx.nn.Linear
    global_avg_pool: Callable[[Float[Array, "batch 256 H W"]], Float[Array, "batch 256"]]
    dropout: eqx.nn.Dropout

    def __init__(self, key: PRNGKeyArray):
        keys = jax.random.split(key, 12)
        
        self.conv1 = eqx.nn.Conv2d(1, 20, kernel_size=3, padding=1, key=keys[0])
        self.norm1 = eqx.nn.GroupNorm(4, 20)
        self.pool1 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = eqx.nn.Conv2d(20, 40, kernel_size=3, padding=1, key=keys[1])
        self.norm2 = eqx.nn.GroupNorm(4, 40)
        self.pool2 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = eqx.nn.Conv2d(40, 80, kernel_size=3, padding=1, key=keys[2])
        self.norm3 = eqx.nn.GroupNorm(4, 80)
        self.pool3 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = eqx.nn.Conv2d(80, 160, kernel_size=3, padding=1, key=keys[3])
        self.norm4 = eqx.nn.GroupNorm(4, 160)
        self.pool4 = eqx.nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.cond_net = FiLMConditioningNetwork(keys[4])
        
        self.film_gen1 = eqx.nn.Linear(128, 20 * 2, key=keys[5])
        self.film_gen2 = eqx.nn.Linear(128, 40 * 2, key=keys[6])
        self.film_gen3 = eqx.nn.Linear(128, 80 * 2, key=keys[7])
        self.film_gen4 = eqx.nn.Linear(128, 160 * 2, key=keys[8])
        
        self.fc1 = eqx.nn.Linear(160, 80, key=keys[9])
        self.fc2 = eqx.nn.Linear(80, 40, key=keys[10])
        self.fc3 = eqx.nn.Linear(40, 15, key=keys[11])
        
        self.global_avg_pool = lambda x: jnp.mean(x, axis=(1, 2))
        
        self.dropout = eqx.nn.Dropout(0.5)

    def apply_film(self, x: Array, cond_embedding: Array, film_gen: eqx.nn.Linear) -> Array:
        film_params = film_gen(cond_embedding) 
        channels = x.shape[0]
        gamma = film_params[:channels]
        beta = film_params[channels:]
        
        gamma = gamma.reshape(channels, 1, 1)
        beta = beta.reshape(channels, 1, 1)
        
        return (1.0 + gamma) * x + beta

    def __call__(self, x: Float[Array, "1 500 500"], 
                 x_cond: Float[Array, "K 1 500 500"],
                 enable_dropout: bool = False,
                 key: PRNGKeyArray | None = None) -> Float[Array, "15"]:
                 
        cond_embs = jax.vmap(self.cond_net)(x_cond)
        cond_emb = jnp.mean(cond_embs, axis=0)
        
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.apply_film(x, cond_emb, self.film_gen1)
        x = jax.nn.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.apply_film(x, cond_emb, self.film_gen2)
        x = jax.nn.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.norm3(x)
        x = self.apply_film(x, cond_emb, self.film_gen3)
        x = jax.nn.relu(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = self.norm4(x)
        x = self.apply_film(x, cond_emb, self.film_gen4)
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

class FiLM_ShuffleNet(eqx.Module):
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
    
    cond_net: FiLMConditioningNetwork
    
    film_gen1: eqx.nn.Linear
    film_gen2: eqx.nn.Linear
    film_gen3: eqx.nn.Linear
    film_gen4: eqx.nn.Linear
    
    def __init__(self, key: PRNGKeyArray):
        keys = jax.random.split(key, 25)
        
        self.conv1 = eqx.nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1, key=keys[0])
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
        
        self.conv5 = eqx.nn.Conv2d(192, 512, kernel_size=1, stride=1, padding=0, key=keys[7])
        self.norm2 = eqx.nn.GroupNorm(1, 512)
        self.fc = eqx.nn.Linear(512, 15, key=keys[8])
        self.dropout = eqx.nn.Dropout(0.5)
        
        self.cond_net = FiLMConditioningNetwork(keys[9])
        
        self.film_gen1 = eqx.nn.Linear(128, 24 * 2, key=keys[10])
        self.film_gen2 = eqx.nn.Linear(128, 48 * 2, key=keys[11])
        self.film_gen3 = eqx.nn.Linear(128, 96 * 2, key=keys[12])
        self.film_gen4 = eqx.nn.Linear(128, 192 * 2, key=keys[13])

    def apply_film(self, x: Array, cond_embedding: Array, film_gen: eqx.nn.Linear) -> Array:
        film_params = film_gen(cond_embedding) 
        channels = x.shape[0]
        gamma = film_params[:channels]
        beta = film_params[channels:]
        
        gamma = gamma.reshape(channels, 1, 1)
        beta = beta.reshape(channels, 1, 1)
        
        return (1.0 + gamma) * x + beta

    def __call__(self, x: Float[Array, "1 500 500"], 
                 x_cond: Float[Array, "K 1 500 500"],
                 enable_dropout: bool = False,
                 key: PRNGKeyArray | None = None) -> Float[Array, "15"]:
                 
        cond_embs = jax.vmap(self.cond_net)(x_cond)
        cond_emb = jnp.mean(cond_embs, axis=0)

        x = jax.nn.relu(self.norm1(self.conv1(x)))
        x = self.pool1(x)
        x = self.apply_film(x, cond_emb, self.film_gen1)
        
        for block in self.stage2:
            x = block(x)
        x = self.apply_film(x, cond_emb, self.film_gen2)
            
        for block in self.stage3:
            x = block(x)
        x = self.apply_film(x, cond_emb, self.film_gen3)
            
        for block in self.stage4:
            x = block(x)
        x = self.apply_film(x, cond_emb, self.film_gen4)

        x = jax.nn.relu(self.norm2(self.conv5(x)))
        x = jnp.mean(x, axis=(1, 2))
        
        x = self.dropout(x, inference=not enable_dropout, key=key)
        x = self.fc(x)
        
        return jax.nn.log_softmax(x)

def cross_entropy(y: Int[Array, " batch"], pred_y: Float[Array, "batch 15"]) -> Float[Array, ""]:
    pred_y = jnp.take_along_axis(pred_y, jnp.expand_dims(y, 1), axis=1)
    return -jnp.mean(pred_y)

def loss(model: eqx.Module, x: Float[Array, "batch 1 500 500"], x_cond: Float[Array, "batch K 1 500 500"], y: Int[Array, " batch"], key: PRNGKeyArray | None=None, enable_dropout: bool=False) -> Float[Array, ""]:
    keys = jax.random.split(key, x.shape[0])
    pred_y = jax.vmap(model, in_axes=(0, 0, None, 0))(x, x_cond, enable_dropout, keys)
    return cross_entropy(y, pred_y)

@eqx.filter_jit
def evaluate_step(model: eqx.Module, x: Float[Array, "batch 1 500 500"], x_cond: Float[Array, "batch K 1 500 500"], y: Int[Array, " batch"], key: PRNGKeyArray | None=None):
    batch_loss = loss(model, x, x_cond, y, key, False)
    keys = jax.random.split(key, x.shape[0])
    logits = jax.vmap(model, in_axes=(0, 0, None, 0))(x, x_cond, False, keys)
    preds = jnp.argmax(logits, axis=1)
    batch_accuracy = jnp.mean(preds == y)
    return batch_loss, batch_accuracy
