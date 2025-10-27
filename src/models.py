"""
F1 Machine Learning Models Module
Implements classification and regression models for race winner and championship prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            mean_squared_error, mean_absolute_error, r2_score,
                            classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class F1MLModels:
    """Machine Learning models for F1 predictions"""
    
    def __init__(self, features_df):
        """
        Initialize ML Models
        
        Parameters:
        -----------
        features_df : pd.DataFrame
            Feature engineered dataset
        """
        self.features_df = features_df.copy()
        self.feature_cols = None
        self.label_encoder = None
        self.scaler = StandardScaler()
        
        # Classification models
        self.clf_models = {}
        self.clf_results = {}
        
        # Regression models
        self.reg_models = {}
        self.reg_results = {}
    
    def prepare_features(self):
        """
        Prepare features for modeling
        
        Returns:
        --------
        X, y_class, y_reg : Features and targets
        """
        print("\nPreparing features for modeling...")
        
        # Drop rows with missing target values
        df = self.features_df.dropna(subset=['Position', 'Points']).copy()
        
        # Select feature columns (numeric only, exclude target and identifier columns)
        exclude_cols = ['Driver', 'RaceID', 'Track', 'Position', 'Points', 'Team', 'Year', 'Round']
        feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
        
        self.feature_cols = feature_cols
        
        # Features
        X = df[feature_cols].copy()
        
        # Fill any remaining NaN values
        X = X.fillna(X.median())
        
        # Classification target: Win (position = 1) vs Not Win
        y_class = (df['Position'] == 1).astype(int)
        
        # Regression target: Final points
        y_reg = df['Points'].values
        
        print(f"✓ Features prepared: {len(feature_cols)} features, {len(X)} samples")
        print(f"  Feature columns: {feature_cols}")
        print(f"  Class distribution: {y_class.value_counts().to_dict()}")
        
        return X, y_class, y_reg, df
    
    def train_classification_models(self, X_train, X_test, y_train, y_test):
        """
        Train classification models for race winner prediction
        
        Parameters:
        -----------
        X_train, X_test, y_train, y_test : Training and testing data
        
        Returns:
        --------
        dict : Dictionary of trained models and results
        """
        print("\n" + "=" * 60)
        print("TRAINING CLASSIFICATION MODELS (Race Winner Prediction)")
        print("=" * 60)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
            'XGBoost': XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            if name == 'Logistic Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
        
        print("\n" + "=" * 60)
        print("CLASSIFICATION TRAINING COMPLETE")
        print("=" * 60)
        
        return results
    
    def train_regression_models(self, X_train, X_test, y_train, y_test):
        """
        Train regression models for championship points prediction
        
        Parameters:
        -----------
        X_train, X_test, y_train, y_test : Training and testing data
        
        Returns:
        --------
        dict : Dictionary of trained models and results
        """
        print("\n" + "=" * 60)
        print("TRAINING REGRESSION MODELS (Championship Points Prediction)")
        print("=" * 60)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'XGBoost': XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            if name == 'Linear Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Evaluate
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'rmse': rmse,
                'mae': mae,
                'r2_score': r2,
                'predictions': y_pred
            }
            
            print(f"  RMSE:      {rmse:.4f}")
            print(f"  MAE:       {mae:.4f}")
            print(f"  R² Score:  {r2:.4f}")
        
        print("\n" + "=" * 60)
        print("REGRESSION TRAINING COMPLETE")
        print("=" * 60)
        
        return results
    
    def train_all_models(self, test_size=0.2, random_state=42):
        """
        Train all classification and regression models
        
        Parameters:
        -----------
        test_size : float
            Proportion of data for testing
        random_state : int
            Random seed for reproducibility
        
        Returns:
        --------
        dict : All results
        """
        print("\n" + "=" * 60)
        print("MACHINE LEARNING MODEL TRAINING")
        print("=" * 60)
        
        # Prepare features
        X, y_class, y_reg, df = self.prepare_features()
        
        # Split data
        X_train, X_test, y_train_class, y_test_class = train_test_split(
            X, y_class, test_size=test_size, random_state=random_state, stratify=y_class
        )
        
        _, _, y_train_reg, y_test_reg = train_test_split(
            X, y_reg, test_size=test_size, random_state=random_state
        )
        
        print(f"\nData split:")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples:  {len(X_test)}")
        
        # Train classification models
        self.clf_results = self.train_classification_models(
            X_train, X_test, y_train_class, y_test_class
        )
        
        # Train regression models
        self.reg_results = self.train_regression_models(
            X_train, X_test, y_train_reg, y_test_reg
        )
        
        # Save test data for later analysis
        self.X_test = X_test
        self.y_test_class = y_test_class
        self.y_test_reg = y_test_reg
        
        return {
            'classification': self.clf_results,
            'regression': self.reg_results
        }
    
    def plot_feature_importance(self, model_name='Random Forest', output_dir='outputs'):
        """
        Plot feature importance for tree-based models
        
        Parameters:
        -----------
        model_name : str
            Name of the model to plot
        output_dir : str
            Directory to save plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if model_name not in self.clf_results:
            print(f"Model {model_name} not found in classification results")
            return
        
        model = self.clf_results[model_name]['model']
        
        if not hasattr(model, 'feature_importances_'):
            print(f"Model {model_name} does not have feature importances")
            return
        
        # Get feature importances
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]  # Top 15 features
        
        # Plot
        plt.figure(figsize=(12, 6))
        plt.title(f'Feature Importance - {model_name}')
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [self.feature_cols[i] for i in indices])
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/feature_importance_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Feature importance plot saved to {output_dir}")
    
    def compare_models(self, output_dir='outputs'):
        """
        Create comparison plots for all models
        
        Parameters:
        -----------
        output_dir : str
            Directory to save plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Classification comparison
        if self.clf_results:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score']
            model_names = list(self.clf_results.keys())
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle('Classification Models Comparison', fontsize=16)
            
            for idx, metric in enumerate(metrics):
                ax = axes[idx // 2, idx % 2]
                values = [self.clf_results[name][metric] for name in model_names]
                ax.bar(model_names, values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
                ax.set_title(f'{metric.replace("_", " ").title()}')
                ax.set_ylim([0, 1])
                ax.set_ylabel('Score')
                ax.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for i, v in enumerate(values):
                    ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/classification_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✓ Classification comparison saved to {output_dir}")
        
        # Regression comparison
        if self.reg_results:
            metrics = ['rmse', 'mae', 'r2_score']
            model_names = list(self.reg_results.keys())
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle('Regression Models Comparison', fontsize=16)
            
            for idx, metric in enumerate(metrics):
                ax = axes[idx]
                values = [self.reg_results[name][metric] for name in model_names]
                ax.bar(model_names, values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
                ax.set_title(f'{metric.upper()}')
                ax.set_ylabel('Score')
                ax.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for i, v in enumerate(values):
                    ax.text(i, v + (max(values) * 0.02), f'{v:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/regression_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✓ Regression comparison saved to {output_dir}")
    
    def save_results(self, output_dir='outputs'):
        """
        Save model results to CSV
        
        Parameters:
        -----------
        output_dir : str
            Directory to save results
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Classification results
        if self.clf_results:
            clf_summary = pd.DataFrame({
                'Model': list(self.clf_results.keys()),
                'Accuracy': [r['accuracy'] for r in self.clf_results.values()],
                'Precision': [r['precision'] for r in self.clf_results.values()],
                'Recall': [r['recall'] for r in self.clf_results.values()],
                'F1-Score': [r['f1_score'] for r in self.clf_results.values()]
            })
            clf_summary.to_csv(f'{output_dir}/classification_results.csv', index=False)
            print(f"✓ Classification results saved to {output_dir}/classification_results.csv")
        
        # Regression results
        if self.reg_results:
            reg_summary = pd.DataFrame({
                'Model': list(self.reg_results.keys()),
                'RMSE': [r['rmse'] for r in self.reg_results.values()],
                'MAE': [r['mae'] for r in self.reg_results.values()],
                'R² Score': [r['r2_score'] for r in self.reg_results.values()]
            })
            reg_summary.to_csv(f'{output_dir}/regression_results.csv', index=False)
            print(f"✓ Regression results saved to {output_dir}/regression_results.csv")


def main():
    """Main function to train models"""
    # Load features
    features_df = pd.read_csv('data/f1_features.csv')
    
    # Initialize models
    ml_models = F1MLModels(features_df)
    
    # Train all models
    results = ml_models.train_all_models(test_size=0.2, random_state=42)
    
    # Plot feature importance
    ml_models.plot_feature_importance('Random Forest', output_dir='outputs')
    ml_models.plot_feature_importance('XGBoost', output_dir='outputs')
    
    # Compare models
    ml_models.compare_models(output_dir='outputs')
    
    # Save results
    ml_models.save_results(output_dir='outputs')
    
    return ml_models, results


if __name__ == "__main__":
    ml_models, results = main()
