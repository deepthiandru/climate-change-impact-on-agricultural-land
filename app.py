# login_app.py
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tkinter import filedialog, scrolledtext
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
import numpy as np

class MLApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Agricultural Impact Analyzer")
        self.master.geometry("1280x850")
        self.master.resizable(True, True)
        self.df = None
        self.models = {}
        self.scores = {}
        self.X_train, self.X_test, self.y_train, self.y_test = [None]*4
        self.poly = None
        self.scaler = None
        self.selected_features = []  

        self.bg_img = Image.open("images/img1.jpg").resize((1350, 900))
        self.bg = ImageTk.PhotoImage(self.bg_img)
        self.bg_label = tk.Label(self.master, image=self.bg)
        self.bg_label.place(relwidth=1, relheight=1)

        self.title = tk.Label(master, text="Climate Change Impact on Agricultural Land Suitability", font=("Helvetica", 30, "bold italic"), fg="white", bg="darkgreen")
        self.title.pack(pady=10)

        self.text_area = scrolledtext.ScrolledText(master, height=22, font=("Consolas", 12), bg="#1e1e1e", fg="#00ff99")
        self.text_area.pack(fill=tk.BOTH, padx=10, pady=(0, 10), expand=True)

        button_frame = tk.Frame(master, bg='#eeeeee')
        button_frame.pack(padx=10, pady=10)

        def styled_button(text, cmd, col):
            return tk.Button(button_frame, text=text, command=cmd, width=22, height=2, bg=col, font=("Arial", 12, "bold"))

        buttons = [
            ("Upload Dataset", self.upload_dataset, 'skyblue'),
            ("Preprocess Data", self.preprocess, 'lightgreen'),
            ("MLP Regressor", self.train_mlp, 'gold'),
            ("XGBoost Regressor", self.train_xgb, 'coral'),
            ("LGBM Regressor", self.train_lgbm, 'coral'),
            ("CatBoost Regressor", self.train_catboost, 'coral'),
            ("LSTM Regressor", self.train_lstm, 'coral'),
            ("Show Accuracy Graph", self.show_graphs, 'mediumpurple'),
            ("Predict", self.predict_best_model, 'skyblue'),
            ("Logout", self.master.quit, 'red')
        ]

        for i, (text, cmd, col) in enumerate(buttons):
            styled_button(text, cmd, col).grid(row=i//5, column=i%5, padx=6, pady=6)

    def log(self, message):
        self.text_area.delete(1.0, tk.END)
        self.text_area.insert(tk.END, message + "\n")

    def upload_dataset(self):
        file_path = filedialog.askopenfilename(initialdir='Dataset',filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            self.df = pd.read_csv(file_path)
            self.log("Dataset Loaded:\n" + str(self.df.head()))
        except Exception as e:
            self.log(f"Error loading dataset: {e}")

    def preprocess(self):
        if self.df is None:
            self.log("Warning: Upload dataset first")
            return
        df = self.df.copy()
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        for col in df.select_dtypes(include='object'):
            df[col] = pd.factorize(df[col])[0]
        df = df[(np.abs(df['Economic_Impact_Million_USD'] - df['Economic_Impact_Million_USD'].mean()) <= (3 * df['Economic_Impact_Million_USD'].std()))]
        corr = df.corr()['Economic_Impact_Million_USD'].abs().sort_values(ascending=False)
        top_features = corr[corr > 0.1].index.tolist()[1:]
        X = df[top_features]
        y = df['Economic_Impact_Million_USD']
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
        X.drop(columns=to_drop, inplace=True)
        self.selected_features = X.columns.tolist()
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.poly = PolynomialFeatures(degree=2, include_bias=False)
        X_poly = self.poly.fit_transform(X_scaled)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)
        self.log(f"Preprocessing Complete.\nTrain size: {self.X_train.shape[0]}\nTest size: {self.X_test.shape[0]}")

    def evaluate(self, name, model):
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        r2 = r2_score(self.y_test, y_pred)
        self.models[name] = model
        self.scores[name] = r2
        self.log(f"{name}\nR2 Score (Accuracy): {r2:.2f}")

    def train_mlp(self):
        self.evaluate("MLP", MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam', max_iter=1500))

    def train_xgb(self):
        self.evaluate("XGBoost", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, verbosity=0))

    def train_lgbm(self):
        self.evaluate("LGBM", LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31))

    def train_catboost(self):
        self.evaluate("CatBoost", CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, verbose=0))

    def train_lstm(self):
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(self.X_train)
        X_test_scaled = scaler.transform(self.X_test)
        X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
        X_test_scaled = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
        model = Sequential()
        model.add(LSTM(128, return_sequences=True, activation='relu', input_shape=(1, X_scaled.shape[2])))
        model.add(Dropout(0.3))
        model.add(LSTM(64, activation='relu'))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        model.fit(X_scaled, self.y_train, epochs=200, verbose=0, callbacks=[early_stop])
        y_pred = model.predict(X_test_scaled)
        r2 = r2_score(self.y_test, y_pred)
        self.models['LSTM'] = model
        self.scores['LSTM'] = r2
        self.log(f"LSTM\nR2 Score (Accuracy): {r2:.2f}")

    def predict_best_model(self):
        if not self.models:
            self.log("Warning: Train at least one model first")
            return
        best_model_name = max(self.scores, key=self.scores.get)
        best_model = self.models[best_model_name]
        file_path = filedialog.askopenfilename(initialdir='Dataset',filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            test_df = pd.read_csv(file_path)
            for col in test_df.select_dtypes(include='object'):
                test_df[col] = pd.factorize(test_df[col])[0]
            test_df.fillna(0, inplace=True)
            test_df = test_df[self.selected_features]  # match training features
            if best_model_name == 'LSTM':
                test_scaled = MinMaxScaler().fit_transform(test_df)
                test_scaled = test_scaled.reshape((test_scaled.shape[0], 1, test_scaled.shape[1]))
                preds = best_model.predict(test_scaled)
                self.log(f"LSTM Predictions:\n" + str(preds[:10].flatten()))
            else:
                test_scaled = self.scaler.transform(test_df)
                test_poly = self.poly.transform(test_scaled)
                preds = best_model.predict(test_poly)
                self.log(f"{best_model_name} Predictions:\n" + str(preds[:10]))
        except Exception as e:
            self.log(f"Prediction Error: {e}")

    def show_graphs(self):
        if not self.scores:
            self.log("Warning: Train models first")
            return
        names = list(self.scores.keys())
        values = list(self.scores.values())
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        sns.barplot(x=names, y=values, ax=ax[0])
        ax[0].set_title('R2 Score Comparison - Bar')
        ax[1].pie(values, labels=names, autopct='%1.1f%%')
        ax[1].set_title('Model Contribution - Pie')
        plt.tight_layout()
        plt.show()

class LoginApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Login Page")
        self.master.geometry("700x500")
        self.bg_img = Image.open("images/img2.jpg").resize((700, 500))
        self.bg = ImageTk.PhotoImage(self.bg_img)
        self.bg_label = tk.Label(self.master, image=self.bg)
        self.bg_label.place(relwidth=1, relheight=1)
        self.frame = tk.Frame(self.master, bg='white', bd=5)
        self.frame.place(relx=0.5, rely=0.5, anchor='center')
        tk.Label(self.frame, text="Username", font=("Arial", 14)).grid(row=0, column=0, padx=10, pady=10)
        self.username_entry = tk.Entry(self.frame, font=("Arial", 14))
        self.username_entry.grid(row=0, column=1, padx=10, pady=10)
        tk.Label(self.frame, text="Password", font=("Arial", 14)).grid(row=1, column=0, padx=10, pady=10)
        self.password_entry = tk.Entry(self.frame, font=("Arial", 14), show='*')
        self.password_entry.grid(row=1, column=1, padx=10, pady=10)
        self.login_btn = tk.Button(self.frame, text="Login", command=self.login, bg='green', fg='white', font=("Arial", 12))
        self.login_btn.grid(row=2, columnspan=2, pady=10)

    def login(self):
        username = self.username_entry.get()
        password = self.password_entry.get()
        if username == "admin" and password == "admin":
            self.master.destroy()
            root = tk.Tk()
            app = MLApp(root)
            root.mainloop()
        else:
            messagebox.showerror("Login Failed", "Invalid Username or Password")

if __name__ == '__main__':
    login_root = tk.Tk()
    app = LoginApp(login_root)
    login_root.mainloop()
