import matplotlib.pyplot as plt

def plot_diamond_production():
    # Data: Global diamond production (2015-2025) in million carats
    years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    production = [130.4, 135.7, 152.1, 148.9, 141.5, 138.6, 131.4, 133.4, 129.8, 128.9, 124.6]
    
    # Plot the graph
    plt.figure(figsize=(10, 5))
    plt.plot(years, production, marker='o', linestyle='-', color='b', label='Diamond Production')
    
    # Labels and title
    plt.xlabel("Year")
    plt.ylabel("Production Volume (Million Carats)")
    plt.title("Global Diamond Production (2015-2025)")
    plt.legend()
    plt.grid(True)
    
    # Show the graph
    plt.show()

# Test the function
if __name__ == "__main__":
    plot_diamond_production()
