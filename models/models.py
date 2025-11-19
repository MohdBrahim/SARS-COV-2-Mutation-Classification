
# MODELS MANAGEMENT - SAVE, LOAD, AND USE MACHINE LEARNING MODELS
# SARS-CoV-2 Mutation Classification Project


import pickle
import joblib
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
from datetime import datetime

# Create models directory structure
os.makedirs('models/trained_models', exist_ok=True)
os.makedirs('models/preprocessors', exist_ok=True)
os.makedirs('models/evaluation', exist_ok=True)


# 1. MODEL TRAINING AND SAVING


def train_and_save_models(X_train, X_test, y_train, y_test, feature_names, target_names):
    """
    Train multiple models and save them with metadata
    """
    print(" Training and saving machine learning models...")
    
    models = {}
    performances = {}
    
    # Initialize models
    models['random_forest'] = RandomForestClassifier(
        n_estimators=100, 
        random_state=42,
        max_depth=10
    )
    
    models['svm'] = SVC(
        kernel='rbf', 
        random_state=42,
        probability=True
    )
    
    models['logistic_regression'] = LogisticRegression(
        random_state=42,
        max_iter=1000
    )
    
    # Train and evaluate each model
    for name, model in models.items():
        print(f" Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Store performance
        performances[name] = {
            'accuracy': round(accuracy, 4),
            'precision': round(report['weighted avg']['precision'], 4),
            'recall': round(report['weighted avg']['recall'], 4),
            'f1_score': round(report['weighted avg']['f1-score'], 4),
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Model metadata
        model_info = {
            'model_type': type(model).__name__,
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'feature_names': feature_names,
            'target_names': target_names.tolist(),
            'classes': list(model.classes_),
            'performance': performances[name],
            'model_parameters': model.get_params()
        }
        
        # Save model
        model_filename = f'models/trained_models/{name}_classifier.pkl'
        with open(model_filename, 'wb') as f:
            pickle.dump({
                'model': model,
                'metadata': model_info
            }, f)
        
        print(f" {name} saved with accuracy: {accuracy:.4f}")
    
    return models, performances


# 2. PREPROCESSORS SAVING


def save_preprocessors(scaler, label_encoder, feature_names):
    """
    Save all preprocessors for future use
    """
    print("Saving preprocessors...")
    
    # Save scaler
    scaler_info = {
        'type': 'StandardScaler',
        'feature_names': feature_names,
        'saved_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    joblib.dump({
        'scaler': scaler,
        'metadata': scaler_info
    }, 'models/preprocessors/standard_scaler.pkl')
    
    # Save label encoder
    encoder_info = {
        'type': 'LabelEncoder',
        'classes': label_encoder.classes_.tolist(),
        'saved_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    joblib.dump({
        'encoder': label_encoder,
        'metadata': encoder_info
    }, 'models/preprocessors/label_encoder.pkl')
    
    print("Preprocessors saved successfully!")


# 3. PERFORMANCE METRICS SAVING


def save_performance_metrics(performances, model_descriptions=None):
    """
    Save model performance metrics and descriptions
    """
    print("📈 Saving performance metrics...")
    
    performance_data = {
        'models': performances,
        'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'project': 'SARS-CoV-2 Mutation Classification',
        'institution': 'King Abdullah International Medical Research Center (KAIMRC)',
        'data_source': 'National Center for Biotechnology Information (NCBI)'
    }
    
    if model_descriptions:
        performance_data['model_descriptions'] = model_descriptions
    
    # Save as JSON
    with open('models/evaluation/model_performance.json', 'w') as f:
        json.dump(performance_data, f, indent=4)

    # Save as CSV for easy viewing
    performance_df = pd.DataFrame(performances).T
    performance_df.to_csv('models/evaluation/performance_metrics.csv')
    
    print("Performance metrics saved!")
    print(f" Best model: {max(performances, key=lambda x: performances[x]['accuracy'])}")


# 4. MODEL LOADING FUNCTIONS


def load_model(model_name):
    """
    Load a specific trained model
    """
    model_path = f'models/trained_models/{model_name}_classifier.pkl'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model {model_name} not found at {model_path}")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    print(f" {model_name} loaded successfully!")
    print(f"   Accuracy: {model_data['metadata']['performance']['accuracy']}")
    print(f"   Trained on: {model_data['metadata']['training_date']}")
    
    return model_data['model'], model_data['metadata']

def load_preprocessors():
    """
    Load all preprocessors
    """
    print("Loading preprocessors...")
    
    # Load scaler
    scaler_data = joblib.load('models/preprocessors/standard_scaler.pkl')
    scaler = scaler_data['scaler']
    
    # Load label encoder
    encoder_data = joblib.load('models/preprocessors/label_encoder.pkl')
    label_encoder = encoder_data['encoder']
    
    print("Preprocessors loaded successfully!")
    return scaler, label_encoder

def load_performance_metrics():
    """
    Load saved performance metrics
    """
    with open('models/evaluation/model_performance.json', 'r') as f:
        metrics = json.load(f)
    
    return metrics


# 5. PREDICTION PIPELINE


def predict_new_mutations(new_data, model_name='random_forest'):
    """
    Complete pipeline for predicting new mutations
    """
    print(f" Predicting mutations using {model_name}...")
    
    # Load model and preprocessors
    model, model_metadata = load_model(model_name)
    scaler, label_encoder = load_preprocessors()
    
    # Ensure new_data is in correct format
    if isinstance(new_data, dict):
        new_data = pd.DataFrame([new_data])
    elif isinstance(new_data, list):
        new_data = pd.DataFrame(new_data)
    
    # Select and order features correctly
    required_features = model_metadata['feature_names']
    new_data = new_data[required_features]
    
    # Preprocess new data
    new_data_scaled = scaler.transform(new_data)
    
    # Make predictions
    predictions = model.predict(new_data_scaled)
    probabilities = model.predict_proba(new_data_scaled)
    
    # Decode predictions
    predicted_categories = label_encoder.inverse_transform(predictions)
    
    # Create results
    results = []
    for i, (pred, prob) in enumerate(zip(predicted_categories, probabilities)):
        confidence = max(prob)
        results.append({
            'mutation_id': f"new_mutation_{i+1}",
            'predicted_category': pred,
            'confidence': round(confidence, 4),
            'probabilities': {
                label_encoder.inverse_transform([j])[0]: round(prob[j], 4) 
                for j in range(len(prob))
            },
            'features': new_data.iloc[i].to_dict()
        })
    
    return results


# 6. MODEL MANAGEMENT UTILITIES


def list_saved_models():
    """
    List all available saved models
    """
    models_dir = 'models/trained_models'
    if not os.path.exists(models_dir):
        print("No models directory found")
        return []
    
    models = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
    
    print(" Available models:")
    for model_file in models:
        model_path = os.path.join(models_dir, model_file)
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            metadata = model_data['metadata']
            print(f"   �� {model_file}")
            print(f"      Type: {metadata['model_type']}")
            print(f"      Accuracy: {metadata['performance']['accuracy']}")
            print(f"      Trained: {metadata['training_date']}")
            print()
    
    return models

def get_model_info(model_name):
    """
    Get detailed information about a specific model
    """
    model, metadata = load_model(model_name)
    
    print(f" Model Information: {model_name}")
    print(f"   Type: {metadata['model_type']}")
    print(f"   Training Date: {metadata['training_date']}")
    print(f"   Features: {metadata['feature_names']}")
    print(f"   Target Classes: {metadata['target_names']}")
    print(f"   Performance:")
    for metric, value in metadata['performance'].items():
        print(f"     - {metric}: {value}")
    
    return metadata


# 7. USAGE EXAMPLE


def usage_example():
    """
    Example of how to use the model management system
    """
    print("Model Management System - Usage Example")
    
    # 1. List available models
    available_models = list_saved_models()
    
    if available_models:
        # 2. Get info about a specific model
        model_info = get_model_info('random_forest')
        
        # 3. Make predictions with new data
        new_mutation_data = {
            'Position': 65,
            'Frequency': 25.5,
            'Count': 85
        }
        
        predictions = predict_new_mutations(new_mutation_data, 'random_forest')
        
        print("\n Prediction Results:")
        for result in predictions:
            print(f"   Mutation: {result['mutation_id']}")
            print(f"   Predicted Category: {result['predicted_category']}")
            print(f"   Confidence: {result['confidence']}")
            print(f"   Probabilities: {result['probabilities']}")
    
    else:
        print(" No trained models found. Please train models first.")


# MAIN EXECUTION


if __name__ == "__main__":
    print("SARS-CoV-2 Model Management System")
    print("=====================================")
    
    # Check if models exist
    if os.path.exists('models/trained_models'):
        usage_example()
    else:
        print("Please train models first using the main analysis notebook.")
        print("This file contains functions for model management only.")

print(" Model management module loaded successfully!")
print(" Available functions:")
print("   - train_and_save_models()")
print("   - save_preprocessors()")
print("   - load_model()")
print("   - predict_new_mutations()")
print("   - list_saved_models()")
