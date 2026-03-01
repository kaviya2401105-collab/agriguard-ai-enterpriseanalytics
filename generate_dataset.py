import pandas as pd
import numpy as np

np.random.seed(42)

data = []

# Healthy (200)
for _ in range(200):
    data.append([
        np.random.randint(90,180),
        np.random.randint(25,32),
        np.random.randint(50,70),
        np.random.randint(35,55),
        np.random.randint(650,850),
        "Healthy"
    ])

# Leaf Spot (150)
for _ in range(150):
    data.append([
        np.random.randint(250,350),
        np.random.randint(30,36),
        np.random.randint(75,85),
        np.random.randint(55,75),
        np.random.randint(550,700),
        "Leaf Spot"
    ])

# Powdery Mildew (150)
for _ in range(150):
    data.append([
        np.random.randint(350,420),
        np.random.randint(32,38),
        np.random.randint(80,90),
        np.random.randint(70,85),
        np.random.randint(450,600),
        "Powdery Mildew"
    ])

# Blight (100)
for _ in range(100):
    data.append([
        np.random.randint(420,550),
        np.random.randint(34,42),
        np.random.randint(85,98),
        np.random.randint(85,100),
        np.random.randint(350,500),
        "Blight"
    ])

columns = ["VOC","Temperature","Humidity","SoilMoisture","LightIntensity","Disease"]

df = pd.DataFrame(data, columns=columns)

df.to_csv("voc_600_dataset.csv", index=False)

print("600 Record Dataset Generated Successfully!")