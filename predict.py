import pandas as pd
import pickle

MODEL_FILENAME = 'comprehensive_predictor_model.pkl'
PREPROCESSOR_FILENAME = 'comprehensive_preprocessor.pkl'



with open(MODEL_FILENAME, 'rb') as file:
    model = pickle.load(file)
with open(PREPROCESSOR_FILENAME, 'rb') as file:
    preprocessor = pickle.load(file)
print("Model and Preprocessor loaded successfully.")


def get_prediction(new_user_data: dict) -> tuple:
    

    df_new = pd.DataFrame([new_user_data])


    if 'Meaningful_Rels' in df_new.columns:
        df_new['Meaningful_Rels_R'] = 6 - df_new['Meaningful_Rels']
        df_new.drop('Meaningful_Rels', axis=1, inplace=True)
        
 
    X_new_processed = preprocessor.transform(df_new)
    
    # predict, classification 1-0
    prediction = model.predict(X_new_processed)[0]
    
    # Get probability
    probability = model.predict_proba(X_new_processed)[0][1]
    
    return int(prediction), float(probability)


if __name__ == '__main__':
    
    example_user_input = {
        'Year': 4,                         
        'Living': 'Family',           
        'Lack_Comp': 4,                   
        'Talk_Friends': 3,                 
        'Understood': 5,                   
        'Rely_On': 2,                      
        'Unknown_Me': 3,                  
        'Meaningful_Rels': 2,             
        'Avoid_Money': 4,                 
        'In_Person_Meetings': 1.5,           
        'Time_Outside_Home': 3,            
        'Weekend_Social': 1,               
        'Phone_Hours': 2,                  
        'Phone_Late_Night': 3,             
        'Sleep_Hours': 8,                
        'Sleep_Restful': 0,                
        'Physical_Activity': 1.5,          
        'Little_Interest': 3,              
        'Ask_Help': 2,                     
        'Department': 'International Relations'
    }

    print("\n Prediction: ")
    level, prob = get_prediction(example_user_input)
    
    level_text = "HIGH Loneliness" if level == 1 else "LOW Loneliness"
    
    print(f"Predicted Loneliness Level: {level_text}")
    print(f"Probability of HIGH Loneliness: {prob * 100:.2f}%")