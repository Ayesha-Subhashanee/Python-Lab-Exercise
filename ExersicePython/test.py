import numpy as np
import matplotlib.pyplot as plt

# Load data safely
data = np.genfromtxt('transistors.dat', delimiter=' ', dtype=float, invalid_raise=False)

# Remove rows with NaN or non-positive values
data = data[~np.isnan(data).any(axis=1)]
data = data[data[:, 1] > 0]

# Split columns
year = data[:, 0]
transistors = data[:, 1]

print("Cleaned data preview:")
print(data[:10])   # Show first 10 rows

# --- Figure 1: Linear scale ---
plt.figure()
plt.scatter(year, transistors, color='blue')
plt.xlabel('Year')
plt.ylabel('Number of transistors')
plt.title('Transistor count (linear scale)')
plt.grid(True)

# --- Figure 2: Logarithmic scale ---
plt.figure()
log_transistors = np.log10(transistors)
plt.scatter(year, log_transistors, color='red')
plt.xlabel('Year')
plt.ylabel('log10(Number of transistors)')
plt.title('Transistor count (log scale)')
plt.grid(True)

# --- Fit line on log10 data ---
k, b = np.polyfit(year, log_transistors, 1)
x = np.linspace(min(year), 2030, 200)
y = k * x + b
plt.plot(x, y, color='black', label=f'y = {k:.4f}x + {b:.2f}')
plt.legend()

# --- Predict transistor count for 2030 ---
y_2030 = k * 2030 + b
N_2030 = 10 ** y_2030
print(f'\nPredicted transistor count in 2030: {N_2030:.3e}')

plt.show()