import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression 
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score


# Define the dataset and the models files.
DATA_PATH = 'data_set/formResponse.csv' 
MODEL_FILENAME = 'comprehensive_predictor_model.pkl'
PREPROCESSOR_FILENAME = 'comprehensive_preprocessor.pkl'


def train_comprehensive_predictor():

    # Read the dataset, and five error if its not
    try:

        df = pd.read_csv(DATA_PATH)
        print(f"1. Full survey data loaded with {len(df)} rows.")
    except FileNotFoundError:
        print(f"ERROR: File not found at {DATA_PATH}. Please ensure your detailed form data is present.")
        return


    # Drop some feautures...
    df.drop(columns=['Timestamp', 'Less_Lonely_Text'], inplace=True) 
    
    #! Reverse score the positive item 'Meaningful_Rels' to align with Loneliness
    df['Meaningful_Rels_R'] = 6 - df['Meaningful_Rels']
    df.drop('Meaningful_Rels', axis=1, inplace=True)

    # Calculate composition loneliness score
    target_questions = ['Lack_Comp', 'Left_Out', 'Isolated', 'Unknown_Me', 'Meaningful_Rels_R']
    df['Composite_Loneliness_Score'] = df[target_questions].sum(axis=1)

    # Creuate the target y 
    CUTOFF = 15 
    df['Loneliness_Level'] = np.where(df['Composite_Loneliness_Score'] > CUTOFF, 1, 0)
    
    #! Exclude left out, isolate, depress...
    EXCLUDED_PREDICTOR_FEATURES = ['Left_Out', 'Isolated', 'Depressed']

    ALL_FEATURES = [col for col in df.columns if col not in ['Composite_Loneliness_Score', 'Loneliness_Level'] + EXCLUDED_PREDICTOR_FEATURES]
    X = df[ALL_FEATURES]
    Y = df['Loneliness_Level']
    
    # Impute missing values (Fill the values in the case that is needed.)
    for col in X.columns:
        if X[col].dtype in ['int64', 'float64']:
            X[col].fillna(X[col].mean(), inplace=True)
        elif X[col].dtype == 'object':
            X[col].fillna('Unknown', inplace=True) 
            X[col] = X[col].astype('category')


    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = ['Living', 'Department'] # Only living situatios is truly categorical.

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features), # make trhe numver smaller, in the same range as all 
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features) # change the data into 0 or 1
        ],
        remainder='drop' 
        )

    # TRAINING SECTION:
    print("\n2. Training Logistic Regression Model")
    model = LogisticRegression(random_state=42, solver='liblinear')
    
    # croos-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    accuracy_scores = []
    
    for train_index, test_index in kf.split(X, Y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        Y_train, Y_test = Y.iloc[train_index], Y.iloc[test_index]
        
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        model.fit(X_train_processed, Y_train)
        Y_hat = model.predict(X_test_processed)
        accuracy_scores.append(accuracy_score(Y_test, Y_hat))

    print(f"   Average K-Fold Accuracy: {np.mean(accuracy_scores):.4f}")

    # deploytment
    X_processed_final = preprocessor.fit_transform(X)
    model.fit(X_processed_final, Y)


    numeric_names = preprocessor.named_transformers_['num'].get_feature_names_out(numerical_features)
    categorical_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    feature_names = np.concatenate([numeric_names, categorical_names])
    coefficients = pd.Series(model.coef_[0], index=feature_names)

    print("\n3. Logistic Regression Coefficients")
    print("Positive Cof -> Increases odds of HIGH Loneliness :(")
    print("Negative Cof -> Decreases odds of HIGH Loneliness :)")
    print("-" * 70)
    print(coefficients.sort_values(ascending=False).round(4))
    print("-" * 70)


    # deploy trained models in the files!
    with open(MODEL_FILENAME, 'wb') as file:
        pickle.dump(model, file)
    with open(PREPROCESSOR_FILENAME, 'wb') as file:
        pickle.dump(preprocessor, file)
        
    print(f"\n4. Model and Preprocessor saved successfully!!!")


train_comprehensive_predictor()