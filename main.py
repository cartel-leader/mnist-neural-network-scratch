import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

data = pd.read_csv('train.csv')

#print(data.head())

data = np.array(data)

m,n = data.shape
np.random.shuffle(data)
train_data = data[0:int(0.8*m),:]
val_data = data[int(0.8*m):m,:]

X_train = train_data[:,1:].T
X_train = X_train/255.0
Y_train = train_data[:,0]
# we took the transpose of the data so that each coloumn shows an image rather than each row showing an image
X_val = val_data[:,1:].T
X_val = X_val/255.0
Y_val = val_data[:,0]
#we divided by 255 to normalize the data so that the values are between 0 and 1 and not y because they are already between 0 to 9

print(X_train.shape)
print(Y_train.shape)
print(X_val.shape)
print(Y_val.shape)

def initialize_parameters():
    W1 = np.random.rand(10,784) - 0.5
    B1 = np.random.rand(10,1) - 0.5
    W2 = np.random.rand(10,10) - 0.5
    B2 = np.random.rand(10,1) - 0.5
    return W1,B1,W2,B2
def relu(x):
    return np.maximum(0,x)

def softmax_calc(x):
    return np.exp(x)/np.sum(np.exp(x),axis=0)

#np.random.rand generates random numbers between 0 and 1, we subtract 0.5 to make them between -0.5 and 0.5
def forward_propagation(W1,B1,W2,B2,X):
    Z1 = W1.dot(X) + B1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) +B2
    A2 = softmax_calc(Z2)
    return Z1,A1,Z2,A2

def one_hot_converter(Y):
  one_hot_Y = np.zeros((Y.size,Y.max()+1))
  one_hot_Y[np.arange(Y.size), Y] = 1
  one_hot_Y = one_hot_Y.T
  return one_hot_Y  

def backward_propagation(W1,B1,W2,B2,Z1,A1,Z2,A2,X,Y):
    one_hot_Y = one_hot_converter(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = (1/m) * (dZ2.dot(A1.T))
    dB2 = (1/m) * np.sum(dZ2)
    dZ1 = W2.T.dot(dZ2) * (Z1>0)
    dW1 = (1/m) * (dZ1.dot(X.T))
    dB1 = (1/m) * np.sum(dZ1)
    return dW1,dB1,dW2,dB2

def update_parameters(W1,B1,W2,B2,dW1,dB1,dW2,dB2,learning_rate = 0.01):
    W1 = W1 - learning_rate*dW1
    B1 = B1 - learning_rate*dB1
    W2 = W2 - learning_rate*dW2
    B2 = B2 - learning_rate*dB2
    return W1,B1,W2,B2

def get_predictions(A2):
    return np.argmax(A2,0)

def get_accuracy(predictions,Y):
    return np.sum(predictions == Y)/Y.size

def gradient_descent(X,Y,iterations, learning_rate):
    W1,B1,W2,B2 = initialize_parameters()
    for i in range(iterations):
        Z1,A1,Z2,A2 = forward_propagation(W1,B1,W2,B2,X)
        dW1,dB1,dW2,dB2 = backward_propagation(W1,B1,W2,B2,Z1,A1,Z2,A2,X,Y)
        W1,B1,W2,B2 = update_parameters(W1,B1,W2,B2,dW1,dB1,dW2,dB2,learning_rate)
        if (i%40) == 0:
            print("Iteration number: ",i)
            print("Accuracy = " , get_accuracy(get_predictions(A2),Y))
    return W1,B1,W2,B2

W1,B1,W2,B2 = gradient_descent(X_train,Y_train,6000,0.01)

Z1val, A1val, Z2val, A2val = forward_propagation(W1, B1, W2, B2, X_val)

# 1. Poori validation accuracy nikalne ke liye
predictions = get_predictions(A2val)
print("Validation Accuracy : ", get_accuracy(predictions, Y_val))

# 2. Sirf ek index ka prediction aur image check karne ke liye
index = 8
print("Predicted label : ", predictions[index])
print("True label : ", Y_val[index])

image = X_val[:, index].reshape((28, 28)) * 255
plt.imshow(image, cmap='gray')
plt.show()