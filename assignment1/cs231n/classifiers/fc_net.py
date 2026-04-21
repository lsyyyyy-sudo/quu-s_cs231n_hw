from builtins import range
from builtins import object
import os
import numpy as np

from ..layers import *
from ..layer_utils import *


class TwoLayerNet(object):
    """
    A two-layer fully-connected neural network with ReLU nonlinearity and
    softmax loss that uses a modular layer design. We assume an input dimension
    of D, a hidden dimension of H, and perform classification over C classes.

    The architecture should be affine - relu - affine - softmax.

    Note that this class does not implement gradient descent; instead, it
    will interact with a separate Solver object that is responsible for running
    optimization.

    The learnable parameters of the model are stored in the dictionary
    self.params that maps parameter names to numpy arrays.
    """

    def __init__(
        self,
        input_dim=3 * 32 * 32,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
    ):
        """
        Initialize a new network.

        Inputs:
        - input_dim: An integer giving the size of the input
        - hidden_dim: An integer giving the size of the hidden layer
        - num_classes: An integer giving the number of classes to classify
        - weight_scale: Scalar giving the standard deviation for random
          initialization of the weights.
        - reg: Scalar giving L2 regularization strength.
        """
        self.params = {}
        self.reg = reg

        ############################################################################
        # TODO: Initialize the weights and biases of the two-layer net. Weights    #
        # should be initialized from a Gaussian centered at 0.0 with               #
        # standard deviation equal to weight_scale, and biases should be           #
        # initialized to zero. All weights and biases should be stored in the      #
        # dictionary self.params, with first layer weights                         #
        # and biases using the keys 'W1' and 'b1' and second layer                 #
        # weights and biases using the keys 'W2' and 'b2'.                         #
        ############################################################################
        W1 = weight_scale * np.random.randn(input_dim, hidden_dim)
        self.params["W1"] = W1
        b1 = np.zeros(hidden_dim)
        self.params["b1"] = b1
        W2 = weight_scale * np.random.randn(hidden_dim, num_classes)
        self.params["W2"] = W2
        b2 = np.zeros(num_classes)
        self.params["b2"] = b2
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

    def loss(self, X, y=None):
        """
        Compute loss and gradient for a minibatch of data.

        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
          scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
          names to gradients of the loss with respect to those parameters.
        """
        scores = None
        ############################################################################
        # TODO: Implement the forward pass for the two-layer net, computing the    #
        # class scores for X and storing them in the scores variable.              #
        ############################################################################
        W1 = self.params['W1']
        b1 = self.params['b1']
        W2 = self.params['W2']
        b2 = self.params['b2']
        X_flat = X.reshape(X.shape[0], np.prod(X.shape[1:]))
        h1 = np.dot(X_flat, W1) + b1
        h1[h1 < 0] = 0
        h2 = np.dot(h1, W2) + b2
        scores = h2
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # If y is None then we are in test mode so just return scores
        if y is None:
            return scores

        loss, grads = 0, {}
        ############################################################################
        # TODO: Implement the backward pass for the two-layer net. Store the loss  #
        # in the loss variable and gradients in the grads dictionary. Compute data #
        # loss using softmax, and make sure that grads[k] holds the gradients for  #
        # self.params[k]. Don't forget to add L2 regularization!                   #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # automated tests, make sure that your L2 regularization includes a factor #
        # of 0.5 to simplify the expression for the gradient.                      #
        ############################################################################
        scores -= np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        lossl = -1 * np.log(probs[range(X.shape[0]), y].reshape(X.shape[0], 1))
        loss = np.sum(lossl) / X.shape[0] + 0.5 * self.reg * (np.sum(W1 * W1) + np.sum(W2 * W2))

        dscores = probs.copy()
        dscores[range(X.shape[0]), y] -= 1
        dscores /= X.shape[0]
        grads["W2"] = np.dot(h1.T, dscores)
        grads["b2"] = np.sum(dscores, axis=0)
        dh1 = np.dot(dscores, W2.T)
        dh1[h1 <= 0] = 0
        grads["W1"] = np.dot(X_flat.T, dh1)
        grads["b1"] = np.sum(dh1, axis=0)
        grads["W1"] += self.reg * W1
        grads["W2"] += self.reg * W2
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads

    def save(self, fname):
      """Save model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      params = self.params
      np.save(fpath, params)
      print(fname, "saved.")
    
    def load(self, fname):
      """Load model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      if not os.path.exists(fpath):
        print(fname, "not available.")
        return False
      else:
        params = np.load(fpath, allow_pickle=True).item()
        self.params = params
        print(fname, "loaded.")
        return True



class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
            This will make the dropout layers deteriminstic so we can gradient check the model.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.params = {}

        ############################################################################
        # TODO: Initialize the parameters of the network, storing all values in    #
        # the self.params dictionary. Store weights and biases for the first layer #
        # in W1 and b1; for the second layer use W2 and b2, etc. Weights should be #
        # initialized from a normal distribution centered at 0 with standard       #
        # deviation equal to weight_scale. Biases should be initialized to zero.   #
        #                                                                          #
        # When using batch normalization, store scale and shift parameters for the #
        # first layer in gamma1 and beta1; for the second layer use gamma2 and     #
        # beta2, etc. Scale parameters should be initialized to ones and shift     #
        # parameters should be initialized to zeros.                               #
        ############################################################################
        # Initializing parameters for the first hidden layer (1)
        self.params["W1"] = weight_scale * np.random.randn(input_dim, hidden_dims[0])
        self.params["b1"] = np.zeros(hidden_dims[0])
        if self.normalization is not None:
            self.params["gamma1"] = np.ones(hidden_dims[0])
            self.params["beta1"] = np.zeros(hidden_dims[0])

        # Initializing parameters for subsequent hidden layers (2 to L-1)
        # Note: hidden_dims has length (L-1)
        for i in range(1, self.num_layers - 1):
            W_key = "W" + str(i + 1)
            b_key = "b" + str(i + 1)
            self.params[W_key] = weight_scale * np.random.randn(hidden_dims[i - 1], hidden_dims[i])
            self.params[b_key] = np.zeros(hidden_dims[i])

            # Initialize normalization parameters if needed
            if self.normalization is not None:
                gamma_key = "gamma" + str(i + 1)
                beta_key = "beta" + str(i + 1)
                self.params[gamma_key] = np.ones(hidden_dims[i])
                self.params[beta_key] = np.zeros(hidden_dims[i])

        # Initializing parameters for the final output layer (L)
        # The input to the final layer is the last hidden dimension
        W_key = "W" + str(self.num_layers)
        b_key = "b" + str(self.num_layers)
        self.params[W_key] = weight_scale * np.random.randn(hidden_dims[-1], num_classes)
        self.params[b_key] = np.zeros(num_classes)

        # Convert all parameters to the correct datatype
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # When using dropout we need to pass a dropout_param dictionary to each
        # dropout layer so that the layer knows the dropout probability and the mode
        # (train / test). You can pass the same dropout_param to each dropout layer.
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {"mode": "train", "p": dropout_keep_ratio}
            if seed is not None:
                self.dropout_param["seed"] = seed

        # With batch normalization we need to keep track of running means and
        # variances, so we need to pass a special bn_param object to each batch
        # normalization layer. You should pass self.bn_params[0] to the forward pass
        # of the first batch normalization layer, self.bn_params[1] to the forward
        # pass of the second batch normalization layer, etc.
        self.bn_params = []
        if self.normalization == "batchnorm":
            self.bn_params = [{"mode": "train"} for i in range(self.num_layers - 1)]
        if self.normalization == "layernorm":
            self.bn_params = [{} for i in range(self.num_layers - 1)]

        # Cast all parameters to the correct datatype.
        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
        """
        X = X.astype(self.dtype)
        mode = "test" if y is None else "train"

        # Set train/test mode for batchnorm params and dropout param since they
        # behave differently during training and testing.
        if self.use_dropout:
            self.dropout_param["mode"] = mode
        if self.normalization == "batchnorm":
            for bn_param in self.bn_params:
                bn_param["mode"] = mode
        scores = None
        X_cur = X
        caches = []
        ############################################################################
        # TODO: Implement the forward pass for the fully connected net, computing  #
        # the class scores for X and storing them in the scores variable.          #
        #                                                                          #
        # When using dropout, you'll need to pass self.dropout_param to each       #
        # dropout forward pass.                                                    #
        #                                                                          #
        # When using batch normalization, you'll need to pass self.bn_params[0] to #
        # the forward pass for the first batch normalization layer, pass           #
        # self.bn_params[1] to the forward pass for the second batch normalization #
        # layer, etc.                                                              #
        ############################################################################
        for i in range(self.num_layers - 1):
            W_key = f"W{i + 1}"
            b_key = f"b{i + 1}"
            X_cur, affine_cache = affine_forward(X_cur, self.params[W_key], self.params[b_key])

            norm_cache = None
            if self.normalization is not None:
                gamma_key = f"gamma{i + 1}"
                beta_key = f"beta{i + 1}"
                bn_param = self.bn_params[i]

                norm_forward_func = batchnorm_forward if self.normalization == 'batchnorm' else layernorm_forward
                X_cur, norm_cache = norm_forward_func(X_cur, self.params[gamma_key], self.params[beta_key], bn_param)

            X_cur, relu_cache = relu_forward(X_cur)

            dropout_cache = None
            if self.use_dropout:
                X_cur, dropout_cache = dropout_forward(X_cur, self.dropout_param)

            caches.append((affine_cache, norm_cache, relu_cache, dropout_cache))

        W_key_f = f"W{self.num_layers}"
        b_key_f = f"b{self.num_layers}"
        scores, cachef = affine_forward(X_cur, self.params[W_key_f], self.params[b_key_f])
        caches.append(cachef)
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        # If test mode return early.
        if mode == "test":
            return scores

        loss, grads = 0.0, {}
        ############################################################################
        # TODO: Implement the backward pass for the fully connected net. Store the #
        # loss in the loss variable and gradients in the grads dictionary. Compute #
        # data loss using softmax, and make sure that grads[k] holds the gradients #
        # for self.params[k]. Don't forget to add L2 regularization!               #
        #                                                                          #
        # When using batch/layer normalization, you don't need to regularize the   #
        # scale and shift parameters.                                              #
        #                                                                          #
        # NOTE: To ensure that your implementation matches ours and you pass the   #
        # automated tests, make sure that your L2 regularization includes a factor #
        # of 0.5 to simplify the expression for the gradient.                      #
        ############################################################################
        # Compute data loss and dscores from the final layer
        loss, dscores = softmax_loss(scores, y)

        # Add L2 regularization to the total loss
        for i in range(self.num_layers):
            W_key = "W" + str(i + 1)
            loss += 0.5 * self.reg * np.sum(self.params[W_key] ** 2)

        # Backward pass for the final affine layer
        cache_final = caches.pop()
        dx, dw, db = affine_backward(dscores, cache_final)
        grads["W" + str(self.num_layers)] = dw + self.reg * self.params["W" + str(self.num_layers)]
        grads["b" + str(self.num_layers)] = db

        # Backward pass through the hidden layers (from L-1 to 1)
        for i in range(self.num_layers - 1, 0, -1):
            affine_cache, norm_cache, relu_cache, dropout_cache = caches.pop()
            W_key = "W" + str(i)
            b_key = "b" + str(i)
            gamma_key = "gamma" + str(i)
            beta_key = "beta" + str(i)

            # The cache structure depends on whether dropout and normalization are used
            if self.use_dropout:
                # Backward pass for dropout
                dx = dropout_backward(dx, dropout_cache)

            dx = relu_backward(dx, relu_cache)

            if self.normalization is not None:
                # Backward pass for normalization (batch or layer)
                norm_backward_func = batchnorm_backward if self.normalization == 'batchnorm' else layernorm_backward
                dx, dgamma, dbeta = norm_backward_func(dx, norm_cache)
                grads[gamma_key] = dgamma
                grads[beta_key] = dbeta

            # Backward pass for affine layer
            dx, dw, db = affine_backward(dx, affine_cache)

            # Store gradients for weights and biases, and add regularization
            grads[W_key] = dw + self.reg * self.params[W_key]
            grads[b_key] = db
        ############################################################################
        #                             END OF YOUR CODE                             #
        ############################################################################

        return loss, grads


    def save(self, fname):
      """Save model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      params = self.params
      np.save(fpath, params)
      print(fname, "saved.")
    
    def load(self, fname):
      """Load model parameters."""
      fpath = os.path.join(os.path.dirname(__file__), "../saved/", fname)
      if not os.path.exists(fpath):
        print(fname, "not available.")
        return False
      else:
        params = np.load(fpath, allow_pickle=True).item()
        self.params = params
        print(fname, "loaded.")
        return True