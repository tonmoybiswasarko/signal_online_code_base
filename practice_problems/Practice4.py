import numpy as np
import matplotlib.pyplot as plt

months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'] 
north = np.array([120, 135, 128, 142, 150, 158, 162, 170, 168, 180, 185, 195]) 
south = np.array([110, 118, 125, 130, 138, 145,  150, 155, 160, 168, 172, 180]) 
central = np.array([100, 108, 115, 120, 130, 140, 148, 152, 158, 165, 170, 175])

xs = np.array(months)

# Figure Canvas initialization
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Company Branch Performance Analysis (2025)", fontsize=16, fontweight='bold')

# --- Plot 1: Line Plot ---
ax1 = axs[0, 0]
ax1.plot(months, north, 'b-', label='North')
ax1.plot(months, south, 'g--', label='South')
ax1.plot(months, central, 'r:', label='Central')
ax1.set_title("Monthly Branch Profit (2025)")
ax1.set_xlabel("Month")
ax1.set_ylabel("Profit (in thousand dollars)")
ax1.legend()
ax1.grid(True)

# plt.show()


ax2 = axs[0, 1]
branches = ['North', 'South', 'Central']
dec_profits = [north[-1], south[-1], central[-1]]
ax2.bar(branches, dec_profits, color=['blue', 'green', 'red'])
ax2.set_title("December Profit Comparison")
ax2.set_xlabel("Branch")
ax2.set_ylabel("Profit (in thousand dollars)")
ax2.legend()
ax2.grid(True)

# plt.show()

# --- Plot 3: Scatter Plot ---
ax3 = axs[1, 0]
ax3.scatter(months, north, color='blue', s=60)
ax3.set_title("North Branch Profit Distribution")
ax3.set_xlabel("Month")
ax3.set_ylabel("Profit (in thousand dollars)")
ax3.grid(True)

# plt.show()

# --- Plot 4: Stacked Quarterly Bar Chart ---
ax4 = axs[1, 1]
quarters = ['Q1', 'Q2', 'Q3', 'Q4']

north_q = np.array([north[0:3].sum(), north[3:6].sum(), north[6:9].sum(), north[9:12].sum()])
south_q = np.array([south[0:3].sum(), south[3:6].sum(), south[6:9].sum(), south[9:12].sum()])
central_q = np.array([central[0:3].sum(), central[3:6].sum(), central[6:9].sum(), central[9:12].sum()])

ax4.bar(quarters, north_q, label='North', color='blue')
ax4.bar(quarters, south_q, bottom=north_q, label='South', color='green')
ax4.bar(quarters, central_q, bottom=north_q + south_q, label='Central', color='red')
ax4.set_title("Quarterly Branch Profit")
ax4.set_xlabel("Quarter")
ax4.set_ylabel("Profit (in thousand dollars)")
ax4.legend()
ax4.grid(axis='y')

plt.tight_layout()
plt.show()