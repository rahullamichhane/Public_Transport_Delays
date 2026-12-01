#!/usr/bin/env python3
"""
Public Transport Delay Prediction Analysis
Using Real TTC 2024 Operational Data

This script performs:
1. Data loading and preprocessing of real TTC delay data
2. Feature engineering (weather, events, time features)
3. Model training with class imbalance handling
4. Comprehensive evaluation with multiple metrics
5. Ablation study
6. Chronological evaluation
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
import joblib
import os
import json

from category_encoders import TargetEncoder

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
DATA_PATH = 'data/processed/ttc_real_2024.csv'
OUTPUT_DIR = 'output'
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')
TABLES_DIR = os.path.join(OUTPUT_DIR, 'tables')
IMAGES_DIR = os.path.join(OUTPUT_DIR, 'images')

for d in [MODELS_DIR, TABLES_DIR, IMAGES_DIR]:
    os.makedirs(d, exist_ok=True)


def load_and_preprocess_data():
    """Load and preprocess the TTC delay data."""
    print("Loading data...")
    df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
    
    # Sort by timestamp for chronological evaluation
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Create delay label: 1 if delay_minutes > 0, else 0
    df['delay_label'] = (df['delay_minutes'] > 0).astype(int)
    
    print(f"Total records: {len(df)}")
    print(f"Delayed records: {df['delay_label'].sum()} ({df['delay_label'].mean()*100:.2f}%)")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    return df


def create_features(df):
    """Create feature matrix and target vector."""
    # Define feature groups
    weather_features = ['temperature', 'precipitation', 'weather_condition']
    event_features = ['event_type']
    time_features = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_peak_hour']
    # Use target encoding for high cardinality features
    low_card_cat = ['route_type', 'direction']  # weather_condition and event_type already in weather/event groups
    high_card_cat = ['route_id', 'location', 'incident']
    
    # All features (no duplicates)
    feature_cols = weather_features + event_features + time_features + low_card_cat + high_card_cat
    
    X = df[feature_cols].copy()
    y = df['delay_label'].copy()
    
    # Identify categorical and numerical columns
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"Categorical features: {cat_cols}")
    print(f"Numerical features: {num_cols}")
    print(f"Total features: {len(feature_cols)}")
    
    return X, y, cat_cols, num_cols, {
        'weather': weather_features,
        'event': event_features,
        'time': time_features,
        'low_card_cat': low_card_cat,
        'high_card_cat': high_card_cat
    }, low_card_cat, high_card_cat


def create_preprocessor(low_card_cols, high_card_cols, num_cols):
    """Create preprocessing pipeline with target encoding for high cardinality features."""
    # Low cardinality: one-hot encoding
    low_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # High cardinality: target encoding
    high_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', TargetEncoder(smoothing=10.0, min_samples_leaf=5))
    ])
    
    # Numerical
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, num_cols),
            ('low_card', low_card_transformer, low_card_cols),
            ('high_card', high_card_transformer, high_card_cols)
        ],
        remainder='drop'
    )
    
    return preprocessor


def get_models(class_weight='balanced'):
    """Get dictionary of models to evaluate."""
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        'K-Nearest Neighbors': KNeighborsClassifier(
            n_neighbors=5, n_jobs=-1
        ),
        'Naive Bayes': GaussianNB(),
        'XGBoost': XGBClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
            eval_metric='logloss', verbosity=0
        )
    }
    return models


def evaluate_model(y_true, y_pred, y_proba=None):
    """Compute comprehensive evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'specificity': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
    }
    
    if y_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
        metrics['pr_auc'] = average_precision_score(y_true, y_proba)
    
    return metrics


def majority_class_baseline(y):
    """Majority class baseline prediction."""
    majority_class = y.mode()[0]
    y_pred = np.full_like(y, majority_class)
    return y_pred


def train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor, models):
    """Train and evaluate all models."""
    results = {}
    
    # Majority class baseline
    print("\nEvaluating majority class baseline...")
    y_pred_baseline = majority_class_baseline(y_test)
    baseline_metrics = evaluate_model(y_test, y_pred_baseline)
    results['Majority-class baseline'] = baseline_metrics
    print(f"  Accuracy: {baseline_metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {baseline_metrics['balanced_accuracy']:.4f}")
    print(f"  Macro F1: {baseline_metrics['macro_f1']:.4f}")
    
    # Train each model
    for name, model in models.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        metrics = evaluate_model(y_test, y_pred, y_proba)
        results[name] = metrics
        
        # Save model
        joblib.dump(pipeline, os.path.join(MODELS_DIR, f'{name.lower().replace(" ", "_")}.pkl'))
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        print(f"  Macro F1: {metrics['macro_f1']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
            print(f"  PR-AUC: {metrics['pr_auc']:.4f}")
    
    return results


def chronological_evaluation(df, preprocessor, models, n_splits=5):
    """Perform chronological (time-series) evaluation."""
    print("\nPerforming chronological evaluation...")
    
    # Prepare features
    feature_cols = [c for c in df.columns if c not in ['timestamp', 'delay_minutes', 'delay_label', 'date', 'vehicle_id']]
    X = df[feature_cols]
    y = df['delay_label']
    
    tscv = TimeSeriesSplit(n_splits=n_splits)
    chronological_results = {name: [] for name in models.keys()}
    chronological_results['Majority-class baseline'] = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        print(f"  Fold {fold+1}/{n_splits}")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Baseline
        y_pred_baseline = majority_class_baseline(y_test)
        baseline_metrics = evaluate_model(y_test, y_pred_baseline)
        chronological_results['Majority-class baseline'].append(baseline_metrics)
        
        # Models
        for name, model in models.items():
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', model)
            ])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            metrics = evaluate_model(y_test, y_pred, y_proba)
            chronological_results[name].append(metrics)
    
    # Average results
    avg_results = {}
    for name, fold_results in chronological_results.items():
        avg_metrics = {}
        for metric in fold_results[0].keys():
            avg_metrics[metric] = np.mean([r[metric] for r in fold_results])
        avg_results[name] = avg_metrics
        print(f"\n{name} (chronological avg):")
        for metric, value in avg_metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    return avg_results


def ablation_study(X_train, X_test, y_train, y_test, low_card_cat, high_card_cat, num_cols, feature_groups, best_model_name, best_model):
    """Perform ablation study by removing feature groups."""
    print("\nPerforming ablation study...")
    
    # Full model
    preprocessor = create_preprocessor(low_card_cat, high_card_cat, num_cols)
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', best_model)
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    full_metrics = evaluate_model(y_test, y_pred, y_proba)
    
    ablation_results = [{
        'config': 'full',
        'removed_group': 'none',
        'n_features': X_train.shape[1],
        **full_metrics
    }]
    
    # Remove each feature group (only weather, event, time as per requirements)
    ablation_groups = {
        'weather': feature_groups['weather'],
        'event': feature_groups['event'],
        'time': feature_groups['time']
    }
    
    for group_name, group_features in ablation_groups.items():
        # Create feature list without this group
        remaining_features = [c for c in X_train.columns if c not in group_features]
        
        if len(remaining_features) == 0:
            continue
        
        X_train_subset = X_train[remaining_features]
        X_test_subset = X_test[remaining_features]
        
        # Update preprocessor for subset
        low_card_subset = [c for c in low_card_cat if c in remaining_features]
        high_card_subset = [c for c in high_card_cat if c in remaining_features]
        num_cols_subset = [c for c in num_cols if c in remaining_features]
        preprocessor_subset = create_preprocessor(low_card_subset, high_card_subset, num_cols_subset)
        
        pipeline_subset = Pipeline([
            ('preprocessor', preprocessor_subset),
            ('classifier', best_model)
        ])
        pipeline_subset.fit(X_train_subset, y_train)
        y_pred_subset = pipeline_subset.predict(X_test_subset)
        y_proba_subset = pipeline_subset.predict_proba(X_test_subset)[:, 1]
        subset_metrics = evaluate_model(y_test, y_pred_subset, y_proba_subset)
        
        ablation_results.append({
            'config': f'without_{group_name}',
            'removed_group': group_name,
            'n_features': len(remaining_features),
            **subset_metrics
        })
        print(f"  Without {group_name}: Macro F1 = {subset_metrics['macro_f1']:.4f}, Balanced Acc = {subset_metrics['balanced_accuracy']:.4f}")
    
    # Calculate deltas
    for i, result in enumerate(ablation_results):
        if i > 0:
            result['delta_macro_f1'] = result['macro_f1'] - full_metrics['macro_f1']
            result['delta_balanced_accuracy'] = result['balanced_accuracy'] - full_metrics['balanced_accuracy']
    
    return ablation_results


def save_results(results, ablation_results, chronological_results):
    """Save all results to CSV files."""
    # Model comparison
    model_df = pd.DataFrame(results).T
    model_df.to_csv(os.path.join(TABLES_DIR, 'model_comparison.csv'))
    print(f"\nSaved model comparison to {TABLES_DIR}/model_comparison.csv")
    
    # Ablation
    ablation_df = pd.DataFrame(ablation_results)
    ablation_df.to_csv(os.path.join(TABLES_DIR, 'ablation.csv'), index=False)
    print(f"Saved ablation results to {TABLES_DIR}/ablation.csv")
    
    # Chronological
    chrono_df = pd.DataFrame(chronological_results).T
    chrono_df.to_csv(os.path.join(TABLES_DIR, 'chronological_evaluation.csv'))
    print(f"Saved chronological evaluation to {TABLES_DIR}/chronological_evaluation.csv")


def generate_dataset_summary(df):
    """Generate dataset summary statistics."""
    summary = {
        'metric': ['records', 'delayed_records', 'delayed_rate', 'date_start', 'date_end', 'n_route_ids'],
        'value': [
            len(df),
            int(df['delay_label'].sum()),
            df['delay_label'].mean(),
            df['timestamp'].min().strftime('%Y-%m-%d %H:%M:%S'),
            df['timestamp'].max().strftime('%Y-%m-%d %H:%M:%S'),
            df['route_id'].nunique()
        ]
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(TABLES_DIR, 'dataset_summary.csv'), index=False)
    
    # Delay by route type
    route_summary = df.groupby('route_type').agg(
        size=('delay_label', 'count'),
        delayed_rate=('delay_label', 'mean')
    ).reset_index()
    route_summary.to_csv(os.path.join(TABLES_DIR, 'delay_by_route_type.csv'), index=False)
    
    print(f"Saved dataset summary to {TABLES_DIR}/dataset_summary.csv")
    print(f"Saved route type summary to {TABLES_DIR}/delay_by_route_type.csv")


def generate_visualizations(df, results, ablation_results, chronological_results, preprocessor, X_train, X_test, y_train, y_test, model_dict):
    """Generate and save visualization images."""
    print("\nGenerating visualizations...")
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    
    # 1. Model Performance Comparison - Balanced Accuracy
    fig, ax = plt.subplots(figsize=(10, 6))
    models = list(results.keys())
    bal_acc = [results[m]['balanced_accuracy'] for m in models]
    colors = ['#2ecc71' if m != 'Majority-class baseline' else '#95a5a6' for m in models]
    bars = ax.barh(models, bal_acc, color=colors, edgecolor='black', height=0.6)
    ax.set_xlabel('Balanced Accuracy')
    ax.set_title('Model Comparison: Balanced Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, bal_acc):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.3f}', va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'model_comparison_balanced_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Model Performance Comparison - Macro F1
    fig, ax = plt.subplots(figsize=(10, 6))
    macro_f1 = [results[m]['macro_f1'] for m in models]
    bars = ax.barh(models, macro_f1, color=colors, edgecolor='black', height=0.6)
    ax.set_xlabel('Macro F1-Score')
    ax.set_title('Model Comparison: Macro F1-Score', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, macro_f1):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.3f}', va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'model_comparison_macro_f1.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. ROC-AUC and PR-AUC
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    model_names = [m for m in models if 'roc_auc' in results[m]]
    roc_auc_vals = [results[m]['roc_auc'] for m in model_names]
    pr_auc_vals = [results[m]['pr_auc'] for m in model_names]
    model_colors = ['#2ecc71' if m != 'Majority-class baseline' else '#95a5a6' for m in model_names]
    
    axes[0].barh(model_names, roc_auc_vals, color=model_colors, edgecolor='black', height=0.6)
    axes[0].set_xlabel('ROC-AUC')
    axes[0].set_title('ROC-AUC by Model', fontsize=14, fontweight='bold')
    axes[0].set_xlim(0, 1)
    for i, (val, name) in enumerate(zip(roc_auc_vals, model_names)):
        axes[0].text(val + 0.01, i, f'{val:.3f}', va='center', fontweight='bold')
    
    axes[1].barh(model_names, pr_auc_vals, color=model_colors, edgecolor='black', height=0.6)
    axes[1].set_xlabel('PR-AUC')
    axes[1].set_title('PR-AUC by Model', fontsize=14, fontweight='bold')
    axes[1].set_xlim(0, 1)
    for i, (val, name) in enumerate(zip(pr_auc_vals, model_names)):
        axes[1].text(val + 0.01, i, f'{val:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'model_comparison_auc.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Specificity vs Recall trade-off
    fig, ax = plt.subplots(figsize=(10, 8))
    model_names_no_baseline = [m for m in models if m != 'Majority-class baseline']
    recall_vals = [results[m]['recall'] for m in model_names_no_baseline]
    specificity_vals = [results[m]['specificity'] for m in model_names_no_baseline]
    bal_acc_vals = [results[m]['balanced_accuracy'] for m in model_names_no_baseline]
    
    scatter = ax.scatter(recall_vals, specificity_vals, s=[b*500 for b in bal_acc_vals], 
                         c=bal_acc_vals, cmap='RdYlGn', alpha=0.7, edgecolors='black', linewidth=1)
    for i, name in enumerate(model_names_no_baseline):
        ax.annotate(name, (recall_vals[i], specificity_vals[i]), xytext=(5, 5), 
                    textcoords='offset points', fontsize=10, fontweight='bold')
    ax.plot([0, 1], [1, 0], 'k--', alpha=0.3, label='Perfect trade-off')
    ax.set_xlabel('Recall (Sensitivity)')
    ax.set_ylabel('Specificity')
    ax.set_title('Recall vs Specificity Trade-off (size = Balanced Accuracy)', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.colorbar(scatter, ax=ax, label='Balanced Accuracy')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'specificity_vs_recall.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Ablation Study
    ablation_df = pd.DataFrame(ablation_results)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Delta Macro F1
    ablation_plot = ablation_df[ablation_df['removed_group'] != 'none'].copy()
    colors_ablation = ['#e74c3c' if x < 0 else '#2ecc71' for x in ablation_plot['delta_macro_f1']]
    axes[0].barh(ablation_plot['removed_group'], ablation_plot['delta_macro_f1'], 
                 color=colors_ablation, edgecolor='black', height=0.6)
    axes[0].axvline(x=0, color='black', linewidth=0.5)
    axes[0].set_xlabel('Δ Macro F1 (negative = important)')
    axes[0].set_title('Ablation Study: Feature Group Importance (Macro F1)', fontsize=14, fontweight='bold')
    for i, val in enumerate(ablation_plot['delta_macro_f1']):
        axes[0].text(val + (0.005 if val >= 0 else -0.025), i, f'{val:.4f}', va='center', fontweight='bold', 
                     ha='left' if val >= 0 else 'right')
    
    # Delta Balanced Accuracy
    colors_ablation2 = ['#e74c3c' if x < 0 else '#2ecc71' for x in ablation_plot['delta_balanced_accuracy']]
    axes[1].barh(ablation_plot['removed_group'], ablation_plot['delta_balanced_accuracy'], 
                 color=colors_ablation2, edgecolor='black', height=0.6)
    axes[1].axvline(x=0, color='black', linewidth=0.5)
    axes[1].set_xlabel('Δ Balanced Accuracy')
    axes[1].set_title('Ablation Study: Feature Group Importance (Balanced Acc)', fontsize=14, fontweight='bold')
    for i, val in enumerate(ablation_plot['delta_balanced_accuracy']):
        axes[1].text(val + (0.005 if val >= 0 else -0.025), i, f'{val:.4f}', va='center', fontweight='bold',
                     ha='left' if val >= 0 else 'right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'ablation_study.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Chronological Evaluation
    chrono_df = pd.DataFrame(chronological_results).T
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    chrono_models = [m for m in chrono_df.index if m != 'Majority-class baseline']
    chrono_bal_acc = [chrono_df.loc[m, 'balanced_accuracy'] for m in chrono_models]
    chrono_macro_f1 = [chrono_df.loc[m, 'macro_f1'] for m in chrono_models]
    
    axes[0].barh(chrono_models, chrono_bal_acc, color='#3498db', edgecolor='black', height=0.6)
    axes[0].set_xlabel('Balanced Accuracy')
    axes[0].set_title('Chronological Evaluation: Balanced Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlim(0, 1)
    for i, val in enumerate(chrono_bal_acc):
        axes[0].text(val + 0.01, i, f'{val:.3f}', va='center', fontweight='bold')
    
    axes[1].barh(chrono_models, chrono_macro_f1, color='#3498db', edgecolor='black', height=0.6)
    axes[1].set_xlabel('Macro F1')
    axes[1].set_title('Chronological Evaluation: Macro F1', fontsize=14, fontweight='bold')
    axes[1].set_xlim(0, 1)
    for i, val in enumerate(chrono_macro_f1):
        axes[1].text(val + 0.01, i, f'{val:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'chronological_evaluation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 7. Data Exploration - Delay Rate by Route Type
    fig, ax = plt.subplots(figsize=(10, 6))
    route_stats = df.groupby('route_type').agg(
        records=('delay_label', 'count'),
        delayed=('delay_label', 'sum'),
        delay_rate=('delay_label', 'mean')
    ).reset_index()
    bars = ax.bar(route_stats['route_type'], route_stats['delay_rate'], color='#e74c3c', edgecolor='black')
    ax.set_ylabel('Delay Rate')
    ax.set_title('Delay Rate by Route Type', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    for bar, val in zip(bars, route_stats['delay_rate']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.1%}', 
                ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'delay_by_route_type.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 8. Delay Rate by Hour of Day
    fig, ax = plt.subplots(figsize=(12, 6))
    hour_stats = df.groupby('hour')['delay_label'].mean().reset_index()
    ax.plot(hour_stats['hour'], hour_stats['delay_label'], marker='o', linewidth=2, markersize=8, color='#3498db')
    ax.fill_between(hour_stats['hour'], hour_stats['delay_label'], alpha=0.2, color='#3498db')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Delay Rate')
    ax.set_title('Delay Rate by Hour of Day', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24))
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'delay_by_hour.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 9. Delay Rate by Month
    fig, ax = plt.subplots(figsize=(10, 6))
    month_stats = df.groupby('month')['delay_label'].mean().reset_index()
    bars = ax.bar(month_stats['month'], month_stats['delay_label'], color='#9b59b6', edgecolor='black')
    ax.set_xlabel('Month')
    ax.set_ylabel('Delay Rate')
    ax.set_title('Delay Rate by Month', fontsize=14, fontweight='bold')
    ax.set_xticks(range(1, 13))
    ax.set_ylim(0, 1)
    for bar, val in zip(bars, month_stats['delay_label']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.1%}', 
                ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'delay_by_month.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 10. Top 15 Incident Types
    fig, ax = plt.subplots(figsize=(10, 8))
    incident_stats = df['incident'].value_counts().head(15)
    bars = ax.barh(range(len(incident_stats)), incident_stats.values, color='#f39c12', edgecolor='black')
    ax.set_yticks(range(len(incident_stats)))
    ax.set_yticklabels(incident_stats.index)
    ax.invert_yaxis()
    ax.set_xlabel('Count')
    ax.set_title('Top 15 Incident Types', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, incident_stats.values):
        ax.text(bar.get_width() + 100, bar.get_y() + bar.get_height()/2, f'{val:,}', 
                va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'top_incidents.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 11. Confusion Matrices for Best Models
    print("  Generating confusion matrices...")
    best_models = ['Random Forest', 'Logistic Regression', 'XGBoost']
    for model_name in best_models:
        if model_name in model_dict:
            model = model_dict[model_name]
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', model)
            ])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=['On Time', 'Delayed'], 
                        yticklabels=['On Time', 'Delayed'],
                        cbar_kws={'label': 'Count'}, ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(f'Confusion Matrix: {model_name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(IMAGES_DIR, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    # 12. Label Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Overall distribution
    label_counts = df['delay_label'].value_counts().sort_index()
    labels = ['On Time', 'Delayed']
    colors_pie = ['#2ecc71', '#e74c3c']
    axes[0].pie(label_counts.values, labels=labels, autopct='%1.1f%%', colors=colors_pie, 
                startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[0].set_title('Overall Delay Label Distribution', fontsize=14, fontweight='bold')
    
    # Train vs Test distribution
    train_dist = y_train.value_counts(normalize=True).sort_index()
    test_dist = y_test.value_counts(normalize=True).sort_index()
    x = np.arange(2)
    width = 0.35
    axes[1].bar(x - width/2, train_dist.values, width, label='Train', color='#3498db', edgecolor='black')
    axes[1].bar(x + width/2, test_dist.values, width, label='Test', color='#9b59b6', edgecolor='black')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(['On Time', 'Delayed'])
    axes[1].set_ylabel('Proportion')
    axes[1].set_title('Label Distribution: Train vs Test', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].set_ylim(0, 1)
    for i, (tr, te) in enumerate(zip(train_dist.values, test_dist.values)):
        axes[1].text(i - width/2, tr + 0.01, f'{tr:.1%}', ha='center', fontweight='bold')
        axes[1].text(i + width/2, te + 0.01, f'{te:.1%}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'label_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 13. Holdout vs Chronological Performance Comparison (Macro F1)
    print("  Generating holdout vs chronological comparison...")
    fig, ax = plt.subplots(figsize=(12, 6))
    model_names_comp = [m for m in results.keys() if m != 'Majority-class baseline' and m in chronological_results]
    
    holdout_macro_f1 = [results[m]['macro_f1'] for m in model_names_comp]
    chrono_macro_f1 = [chronological_results[m]['macro_f1'] for m in model_names_comp]
    
    x = np.arange(len(model_names_comp))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, holdout_macro_f1, width, label='Holdout Test (20%)', color='#3498db', edgecolor='black')
    bars2 = ax.bar(x + width/2, chrono_macro_f1, width, label='Chronological (5-fold TimeSeriesSplit)', color='#e67e22', edgecolor='black')
    
    ax.set_ylabel('Macro F1-Score')
    ax.set_title('Holdout vs Chronological Evaluation: Macro F1 Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names_comp, rotation=15, ha='right')
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars1, holdout_macro_f1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', 
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    for bar, val in zip(bars2, chrono_macro_f1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', 
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Add delta annotations
    for i, (h, c) in enumerate(zip(holdout_macro_f1, chrono_macro_f1)):
        delta = h - c
        color = '#2ecc71' if delta >= 0 else '#e74c3c'
        ax.annotate(f'Δ={delta:+.3f}', xy=(i, max(h, c) + 0.05), ha='center', 
                    fontweight='bold', color=color, fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'holdout_vs_chronological_macro_f1.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 14. Model Comparison Summary (all metrics in one chart)
    fig, ax = plt.subplots(figsize=(14, 8))
    metrics_to_plot = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1', 'macro_f1', 'roc_auc', 'pr_auc']
    model_names_plot = [m for m in results.keys() if m != 'Majority-class baseline']
    
    data = np.zeros((len(model_names_plot), len(metrics_to_plot)))
    for i, model in enumerate(model_names_plot):
        for j, metric in enumerate(metrics_to_plot):
            data[i, j] = results[model].get(metric, 0)
    
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics_to_plot)))
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics_to_plot], rotation=45, ha='right')
    ax.set_yticks(np.arange(len(model_names_plot)))
    ax.set_yticklabels(model_names_plot)
    
    for i in range(len(model_names_plot)):
        for j in range(len(metrics_to_plot)):
            text = ax.text(j, i, f'{data[i, j]:.3f}', ha='center', va='center', 
                          color='black' if data[i, j] > 0.5 else 'black', fontweight='bold', fontsize=10)
    
    ax.set_title('Model Performance Heatmap (All Metrics)', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Score')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'model_comparison_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualizations to {IMAGES_DIR}/")


def main():
    print("=" * 60)
    print("Public Transport Delay Prediction - TTC 2024 Data")
    print("=" * 60)
    
    # Load and preprocess data
    df = load_and_preprocess_data()
    generate_dataset_summary(df)
    
    # Create features
    X, y, cat_cols, num_cols, feature_groups, low_card_cat, high_card_cat = create_features(df)
    
    # Create preprocessor
    preprocessor = create_preprocessor(low_card_cat, high_card_cat, num_cols)
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    
    # Split data (chronological split - last 20% as test)
    split_idx = int(len(df) * (1 - TEST_SIZE))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"Train delay rate: {y_train.mean():.4f}, Test delay rate: {y_test.mean():.4f}")
    
    # Get models
    models = get_models(class_weight='balanced')
    
    # Train and evaluate
    results = train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor, models)
    
    # Chronological evaluation
    chronological_results = chronological_evaluation(df, preprocessor, models)
    
    # Ablation study with best model (XGBoost)
    best_model = models['XGBoost']
    ablation_results = ablation_study(X_train, X_test, y_train, y_test, low_card_cat, high_card_cat, num_cols, feature_groups, 'XGBoost', best_model)
    
    # Save all results
    save_results(results, ablation_results, chronological_results)
    
    # Generate visualizations
    generate_visualizations(df, results, ablation_results, chronological_results, preprocessor, X_train, X_test, y_train, y_test, models)
    
    # Save preprocessor
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()