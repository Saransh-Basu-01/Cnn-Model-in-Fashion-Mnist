from torchvision import datasets
import matplotlib.pyplot as plt
import os

# Load Fashion-MNIST
fashion = datasets.FashionMNIST(root='./data', train=True, download=False)

# Class names
classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Create folder
os.makedirs('fashion_images', exist_ok=True)

# Save 10 images (just use numbers to avoid issues)
for i in range(10):
    image, label = fashion[i]
    plt.imsave(f'fashion_images/{i}.png', image, cmap='gray')
    print(f'Saved: {classes[label]} (index: {i})')

print('✅ Done! 10 images saved as 0.png to 9.png')