<h1 text-align = "centre" >Diamond Cost Prediction</h1>

##  Description
Diamond Cost Prediction is a Python-based machine learning project that predicts the cost of a diamond using regression models. Users can enter key features like carat, cut, color, clarity, and other attributes directly in the terminal, and the model outputs an estimated price.

---

##  Problem Statement
Accurately predicting diamond prices is challenging due to multiple influencing factors like carat weight, cut quality, color and clarity grades. This project applies machine learning regression techniques to estimate diamond costs based on these features.

---

##  Features
- Predicts diamond price using trained ML model
- Accepts user input via terminal
- Uses regression models for prediction
- Easy to run and understand
- Useful for practice and educational purposes

---

##  Tech Stack
- Python  
- Pandas  
- NumPy  
- Scikit-Learn (Regression Models)

---

##  Project Structure
    ```text
    Diamond-cost-prediction/
    ├── pycache/
    ├── data/
    ├── diamond.py
    ├── diamond_production.py
    ├── diamond-ManognaM.py
    ├── type_of_the_Diamond.csv
    ├── type_of_the_Diamond.json
    ├── .gitignore
    ├── diamond (documentation).dotx
    └── README.md

---

##  Installation & Run
    1. Clone the Repo
       git clone https://github.com/MuleManogna5/Diamond-cost-prediction.git
       cd Diamond-cost-prediction
    2. Install Dependencies
       Make sure Python is installed.
       pip install pandas numpy scikit-learn  
    3. Run the Program
       python diamond.py

---

###  Sample Terminal Run

    ```text
    Enter diamond details:
    Carat: 2
    Cut (Fair/Good/Very Good/Premium/Ideal): Good
    Color (D–J): F
    Clarity (I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF): SI2
    Depth: 3
    Table: 4
    X (mm): 2
    Y (mm): 2
    Z (mm): 2

    Predicted Price: $5480.98 (~₹4,54,921.16)

(Note: these values are sample; actual output depends on your model implementation.)

---

### Use Cases
- Educational project for ML regression
- Practice handling real-world dataset attributes
- Compare regression model performance
- Terminal-based ML CLI practice

---

###  Learning Outcomes
- Handling real tabular data (Pandas)
- Model training & evaluation with Scikit-Learn
- Regression techniques for prediction
- Terminal interaction in Python

---

###  Author

**Manogna M**  
B.Tech Student  

- GitHub: https://github.com/MuleManogna5  
- Email: manognareddymule@gmail.com

