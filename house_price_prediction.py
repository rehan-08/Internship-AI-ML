"""
House Price Prediction Project
Compatible with VSCode and local execution
"""

# ============================================================================
# 1. IMPORT LIBRARIES
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set consistent style for all plots
plt.style.use('default')
sns.set_style("whitegrid")

# ============================================================================
# 2. DATA LOADING FUNCTION
# ============================================================================
def load_housing_data():
    """
    Load the California Housing dataset
    """
    print("Loading California Housing dataset...")
    housing = fetch_california_housing()
    
    # Create DataFrame
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['Price'] = housing.target
    
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Features: {', '.join(housing.feature_names)}")
    print(f"Target variable: Price")
    
    return df, housing.feature_names

# ============================================================================
# 3. EXPLORATORY DATA ANALYSIS FUNCTIONS
# ============================================================================
def perform_eda(df):
    """
    Perform exploratory data analysis
    """
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Basic information
    print("\n1. DATASET INFORMATION:")
    print(f"   - Total samples: {df.shape[0]}")
    print(f"   - Total features: {df.shape[1] - 1} (excluding target)")
    
    # Data types
    print("\n2. DATA TYPES:")
    print(df.dtypes)
    
    # Missing values
    print("\n3. MISSING VALUES CHECK:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   ✓ No missing values found")
    else:
        print(missing[missing > 0])
    
    # Basic statistics
    print("\n4. BASIC STATISTICS:")
    print(df.describe().round(2))
    
    return df

# ============================================================================
# 4. VISUALIZATION FUNCTIONS
# ============================================================================
def create_visualizations(df, feature_names):
    """
    Create all visualizations
    """
    print("\n" + "="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    # Create a figure with subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Price Distribution (top-left)
    ax1 = plt.subplot(3, 3, 1)
    ax1.hist(df['Price'], bins=50, edgecolor='black', color='skyblue', alpha=0.7)
    ax1.set_xlabel('Price (in $100,000s)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of House Prices')
    ax1.grid(True, alpha=0.3)
    
    # 2. Feature distributions (remaining subplots)
    for i, feature in enumerate(feature_names[:8]):
        ax = plt.subplot(3, 3, i+2)
        ax.hist(df[feature], bins=30, edgecolor='black', color='lightcoral', alpha=0.7)
        ax.set_xlabel(feature)
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution of {feature}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    # 3. Correlation Heatmap
    print("\nGenerating correlation heatmap...")
    plt.figure(figsize=(12, 8))
    correlation_matrix = df.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    # Plot heatmap
    sns.heatmap(correlation_matrix, 
                mask=mask,
                annot=True, 
                cmap='RdBu_r',
                center=0,
                fmt='.2f',
                linewidths=0.5,
                square=True,
                cbar_kws={"shrink": 0.8})
    
    plt.title('Feature Correlation Heatmap', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    # 4. Scatter plots of top 3 correlated features with price
    print("\nGenerating scatter plots...")
    # Find top 3 features most correlated with price
    price_correlations = correlation_matrix['Price'].abs().sort_values(ascending=False)
    top_features = price_correlations.index[1:4]  # Exclude price itself
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, feature in enumerate(top_features):
        axes[idx].scatter(df[feature], df['Price'], alpha=0.5, color='green', s=10)
        axes[idx].set_xlabel(feature)
        axes[idx].set_ylabel('Price')
        axes[idx].set_title(f'{feature} vs Price\nCorr: {correlation_matrix.loc[feature, "Price"]:.3f}')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_vs_price.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    return correlation_matrix

# ============================================================================
# 5. DATA PREPROCESSING FUNCTION
# ============================================================================
def preprocess_data(df):
    """
    Preprocess the data (handle missing values, outliers, etc.)
    """
    print("\n" + "="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    
    df_processed = df.copy()
    
    # Check for missing values
    missing_values = df_processed.isnull().sum()
    if missing_values.sum() > 0:
        print(f"Found {missing_values.sum()} missing values. Handling them...")
        # Fill with median for numerical columns
        for col in df_processed.columns:
            if df_processed[col].isnull().sum() > 0:
                median_val = df_processed[col].median()
                df_processed[col].fillna(median_val, inplace=True)
        print("✓ Missing values handled")
    else:
        print("✓ No missing values to handle")
    
    # Handle outliers using IQR method (capping)
    print("\nHandling outliers...")
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        Q1 = df_processed[col].quantile(0.25)
        Q3 = df_processed[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Cap outliers
        df_processed[col] = np.clip(df_processed[col], lower_bound, upper_bound)
    
    print(f"✓ Outliers capped using IQR method")
    print(f"✓ Processed data shape: {df_processed.shape}")
    
    return df_processed

# ============================================================================
# 6. FEATURE ENGINEERING FUNCTION
# ============================================================================
def engineer_features(df, feature_names):
    """
    Create new features for better prediction
    """
    print("\n" + "="*60)
    print("FEATURE ENGINEERING")
    print("="*60)
    
    df_engineered = df.copy()
    original_features = list(df_engineered.columns)
    
    print(f"Original number of features: {len(original_features)}")
    
    # 1. Create room-to-bedroom ratio
    if 'AveRooms' in df_engineered.columns and 'AveBedrms' in df_engineered.columns:
        df_engineered['Room_to_Bed_Ratio'] = df_engineered['AveRooms'] / df_engineered['AveBedrms']
        print("✓ Created Room_to_Bed_Ratio feature")
    
    # 2. Create income squared (non-linear relationship)
    if 'MedInc' in df_engineered.columns:
        df_engineered['MedInc_Squared'] = df_engineered['MedInc'] ** 2
        print("✓ Created MedInc_Squared feature")
    
    # 3. Create house age groups
    if 'HouseAge' in df_engineered.columns:
        bins = [0, 10, 20, 30, 40, 50, 100]
        labels = ['0-10', '11-20', '21-30', '31-40', '41-50', '51+']
        df_engineered['HouseAge_Group'] = pd.cut(df_engineered['HouseAge'], bins=bins, labels=labels)
        # Convert to dummy variables
        age_dummies = pd.get_dummies(df_engineered['HouseAge_Group'], prefix='AgeGroup')
        df_engineered = pd.concat([df_engineered, age_dummies], axis=1)
        df_engineered = df_engineered.drop('HouseAge_Group', axis=1)
        print("✓ Created HouseAge_Group dummy features")
    
    # 4. Create total rooms (if population and average occupancy available)
    if 'Population' in df_engineered.columns and 'AveOccup' in df_engineered.columns:
        df_engineered['Estimated_Total_Rooms'] = df_engineered['Population'] * df_engineered['AveOccup']
        print("✓ Created Estimated_Total_Rooms feature")
    
    print(f"New number of features: {len(df_engineered.columns)}")
    print(f"Added {len(df_engineered.columns) - len(original_features)} new features")
    
    return df_engineered

# ============================================================================
# 7. DATA PREPARATION FUNCTION
# ============================================================================
def prepare_train_test_data(df, target_col='Price', test_size=0.2, random_state=42):
    """
    Split data and scale features
    """
    print("\n" + "="*60)
    print("PREPARING TRAINING AND TESTING DATA")
    print("="*60)
    
    # Separate features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        shuffle=True
    )
    
    print(f"\nData split complete:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Testing set: {X_test.shape[0]} samples")
    print(f"  Total features: {X_train.shape[1]}")
    
    # Scale the features
    print("\nScaling features...")
    scaler = StandardScaler()
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for better readability
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
    
    print("✓ Features scaled using StandardScaler")
    
    return X_train_scaled_df, X_test_scaled_df, y_train, y_test, scaler, X.columns

# ============================================================================
# 8. MODEL TRAINING FUNCTION
# ============================================================================
def train_linear_regression(X_train, y_train):
    """
    Train a linear regression model
    """
    print("\n" + "="*60)
    print("TRAINING LINEAR REGRESSION MODEL")
    print("="*60)
    
    # Initialize model
    model = LinearRegression()
    
    # Train model
    print("Training model...")
    model.fit(X_train, y_train)
    
    # Display model information
    print(f"\nModel trained successfully!")
    print(f"Model intercept: {model.intercept_:.6f}")
    print(f"Number of coefficients: {len(model.coef_)}")
    
    return model

# ============================================================================
# 9. MODEL EVALUATION FUNCTION
# ============================================================================
def evaluate_model(model, X_train, X_test, y_train, y_test, feature_names):
    """
    Evaluate model performance
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'Training': {
            'MSE': mean_squared_error(y_train, y_train_pred),
            'RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'MAE': mean_absolute_error(y_train, y_train_pred),
            'R2': r2_score(y_train, y_train_pred)
        },
        'Testing': {
            'MSE': mean_squared_error(y_test, y_test_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'MAE': mean_absolute_error(y_test, y_test_pred),
            'R2': r2_score(y_test, y_test_pred)
        }
    }
    
    # Display metrics in a table
    print("\nPERFORMANCE METRICS:")
    print("-" * 60)
    print(f"{'Metric':<15} {'Training':<15} {'Testing':<15}")
    print("-" * 60)
    
    for metric in ['MSE', 'RMSE', 'MAE', 'R2']:
        train_val = metrics['Training'][metric]
        test_val = metrics['Testing'][metric]
        
        if metric == 'R2':
            print(f"{metric:<15} {train_val:<15.4f} {test_val:<15.4f}")
        else:
            print(f"{metric:<15} {train_val:<15.4f} {test_val:<15.4f}")
    
    print("-" * 60)
    
    # Create visualizations
    create_evaluation_plots(y_train, y_train_pred, y_test, y_test_pred)
    
    # Show feature importance
    show_feature_importance(model, feature_names)
    
    return metrics, y_test_pred

# ============================================================================
# 10. VISUALIZATION FUNCTIONS FOR EVALUATION
# ============================================================================
def create_evaluation_plots(y_train, y_train_pred, y_test, y_test_pred):
    """
    Create evaluation plots
    """
    print("\nGenerating evaluation plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Training: Actual vs Predicted
    axes[0, 0].scatter(y_train, y_train_pred, alpha=0.5, color='blue', s=20)
    axes[0, 0].plot([y_train.min(), y_train.max()], 
                   [y_train.min(), y_train.max()], 
                   'r--', lw=2, label='Perfect Prediction')
    axes[0, 0].set_xlabel('Actual Prices (Training)')
    axes[0, 0].set_ylabel('Predicted Prices (Training)')
    axes[0, 0].set_title('Training Set: Actual vs Predicted')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Testing: Actual vs Predicted
    axes[0, 1].scatter(y_test, y_test_pred, alpha=0.5, color='green', s=20)
    axes[0, 1].plot([y_test.min(), y_test.max()], 
                   [y_test.min(), y_test.max()], 
                   'r--', lw=2, label='Perfect Prediction')
    axes[0, 1].set_xlabel('Actual Prices (Testing)')
    axes[0, 1].set_ylabel('Predicted Prices (Testing)')
    axes[0, 1].set_title('Testing Set: Actual vs Predicted')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Residual plot for testing set
    residuals = y_test - y_test_pred
    axes[1, 0].scatter(y_test_pred, residuals, alpha=0.5, color='purple', s=20)
    axes[1, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1, 0].set_xlabel('Predicted Values')
    axes[1, 0].set_ylabel('Residuals')
    axes[1, 0].set_title('Residual Plot (Testing Set)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Distribution of residuals
    axes[1, 1].hist(residuals, bins=50, edgecolor='black', color='orange', alpha=0.7)
    axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Residuals')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of Residuals')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_evaluation.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    print("✓ Evaluation plots saved as 'model_evaluation.png'")

def show_feature_importance(model, feature_names):
    """
    Display feature importance based on coefficients
    """
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    # Create DataFrame with coefficients
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_,
        'Abs_Coefficient': np.abs(model.coef_)
    })
    
    # Sort by absolute coefficient
    importance_df = importance_df.sort_values('Abs_Coefficient', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print("-" * 50)
    print(f"{'Feature':<30} {'Coefficient':<15} {'Abs Value':<15}")
    print("-" * 50)
    
    for idx, row in importance_df.head(10).iterrows():
        print(f"{row['Feature']:<30} {row['Coefficient']:<15.6f} {row['Abs_Coefficient']:<15.6f}")
    
    print("-" * 50)
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    top_features = importance_df.head(15)
    
    colors = ['red' if coef < 0 else 'green' for coef in top_features['Coefficient']]
    
    bars = plt.barh(range(len(top_features)), top_features['Abs_Coefficient'], color=colors)
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Absolute Coefficient Value')
    plt.title('Top 15 Feature Importance (by Absolute Coefficient)')
    plt.gca().invert_yaxis()  # Highest on top
    
    # Add coefficient values
    for i, (bar, coef) in enumerate(zip(bars, top_features['Coefficient'])):
        plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{coef:.4f}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    print("✓ Feature importance plot saved as 'feature_importance.png'")
    
    return importance_df

# ============================================================================
# 11. PREDICTION FUNCTION
# ============================================================================
def make_prediction(model, scaler, feature_names):
    """
    Make predictions for new houses
    """
    print("\n" + "="*60)
    print("MAKING PREDICTIONS FOR NEW HOUSES")
    print("="*60)
    
    # Example 1: Average house
    example_1 = {
        'MedInc': 3.0,          # Median income
        'HouseAge': 20,         # House age
        'AveRooms': 5.0,        # Average rooms
        'AveBedrms': 1.0,       # Average bedrooms
        'Population': 1500,     # Population
        'AveOccup': 3.0,        # Average occupancy
        'Latitude': 34.0,       # Latitude
        'Longitude': -118.0,    # Longitude
    }
    
    # Example 2: High-end house
    example_2 = {
        'MedInc': 8.0,          # High median income
        'HouseAge': 5,          # New house
        'AveRooms': 8.0,        # More rooms
        'AveBedrms': 2.0,       # More bedrooms
        'Population': 800,      # Less population
        'AveOccup': 2.0,        # Lower occupancy
        'Latitude': 34.5,       # Different location
        'Longitude': -118.5,    # Different location
    }
    
    # Example 3: Low-end house
    example_3 = {
        'MedInc': 1.5,          # Low median income
        'HouseAge': 45,         # Old house
        'AveRooms': 3.0,        # Few rooms
        'AveBedrms': 1.0,       # Few bedrooms
        'Population': 3000,     # High population
        'AveOccup': 4.0,        # High occupancy
        'Latitude': 33.5,       # Different location
        'Longitude': -117.5,    # Different location
    }
    
    examples = [example_1, example_2, example_3]
    example_names = ['Average House', 'High-End House', 'Low-End House']
    
    predictions = []
    
    for i, (example, name) in enumerate(zip(examples, example_names), 1):
        # Create DataFrame
        example_df = pd.DataFrame([example])
        
        # Add engineered features if they exist in our model
        if 'Room_to_Bed_Ratio' in feature_names:
            example_df['Room_to_Bed_Ratio'] = example_df['AveRooms'] / example_df['AveBedrms']
        
        if 'MedInc_Squared' in feature_names:
            example_df['MedInc_Squared'] = example_df['MedInc'] ** 2
        
        if 'Estimated_Total_Rooms' in feature_names:
            example_df['Estimated_Total_Rooms'] = example_df['Population'] * example_df['AveOccup']
        
        # Add any missing engineered features with 0
        for feature in feature_names:
            if feature not in example_df.columns:
                example_df[feature] = 0
        
        # Reorder columns to match training data
        example_df = example_df[feature_names]
        
        # Scale features
        example_scaled = scaler.transform(example_df)
        
        # Make prediction
        predicted_price = model.predict(example_scaled)[0]
        predictions.append(predicted_price)
        
        # Display result
        print(f"\n{name}:")
        print(f"  Features: MedInc=${example['MedInc']:,.1f}K, "
              f"Age={example['HouseAge']} yrs, "
              f"Rooms={example['AveRooms']:.1f}")
        print(f"  Predicted Price: ${predicted_price * 100000:,.2f}")
        print(f"  (in original units: {predicted_price:.4f})")
    
    return predictions

# ============================================================================
# 12. MAIN EXECUTION FUNCTION
# ============================================================================
def main():
    """
    Main function to run the complete pipeline
    """
    print("\n" + "="*60)
    print("HOUSE PRICE PREDICTION PROJECT")
    print("="*60)
    print("A complete machine learning pipeline for predicting house prices")
    print("="*60)
    
    try:
        # Step 1: Load data
        df, original_features = load_housing_data()
        
        # Step 2: Exploratory Data Analysis
        df = perform_eda(df)
        
        # Step 3: Create visualizations
        correlation_matrix = create_visualizations(df, original_features)
        
        # Step 4: Preprocess data
        df_processed = preprocess_data(df)
        
        # Step 5: Feature engineering
        df_engineered = engineer_features(df_processed, original_features)
        
        # Step 6: Prepare data for modeling
        X_train, X_test, y_train, y_test, scaler, feature_names = prepare_train_test_data(df_engineered)
        
        # Step 7: Train model
        model = train_linear_regression(X_train, y_train)
        
        # Step 8: Evaluate model
        metrics, predictions = evaluate_model(model, X_train, X_test, y_train, y_test, feature_names)
        
        # Step 9: Make predictions
        new_predictions = make_prediction(model, scaler, feature_names)
        
        # Step 10: Summary
        print("\n" + "="*60)
        print("PROJECT SUMMARY")
        print("="*60)
        print("✓ Data loaded and explored")
        print("✓ Visualizations created and saved")
        print("✓ Data preprocessed and features engineered")
        print("✓ Linear Regression model trained")
        print(f"✓ Model R² Score: {metrics['Testing']['R2']:.4f}")
        print(f"✓ Model RMSE: {metrics['Testing']['RMSE']:.4f}")
        print("✓ Predictions made for example houses")
        print("\nFiles saved:")
        print("  - feature_distributions.png")
        print("  - correlation_heatmap.png")
        print("  - feature_vs_price.png")
        print("  - model_evaluation.png")
        print("  - feature_importance.png")
        print("\nProject completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("Please check your installation or dataset availability.")
        return None

# ============================================================================
# 13. RUN THE PROGRAM
# ============================================================================
if __name__ == "__main__":
    # Check if required packages are installed
    try:
        import sklearn
        print("All required packages are installed.")
    except ImportError as e:
        print(f"Missing package: {e}")
        print("Please install required packages:")
        print("pip install pandas numpy matplotlib seaborn scikit-learn")
    
    # Run the main function
    main()
    
    print("\n" + "="*60)
    print("Thank you for using the House Price Prediction System!")
    print("="*60)