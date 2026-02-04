# Iris Flower Classification - Complete Project
# Copy and paste all code below into a single Python file in VS Code

# ============================================================================
# 1. IMPORT ALL REQUIRED LIBRARIES
# ============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ============================================================================
# 2. LOAD AND EXPLORE THE DATASET
# ============================================================================
print("=" * 70)
print("IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 70)

# Load the Iris dataset
iris = datasets.load_iris()

# Create DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

# Display dataset information
print("\n📊 DATASET INFORMATION")
print("-" * 40)
print(f"Dataset shape: {df.shape}")
print(f"Number of samples: {len(df)}")
print(f"Number of features: {len(iris.feature_names)}")
print(f"Number of classes: {len(iris.target_names)}")

print("\n🔍 First 5 rows of the dataset:")
print(df.head())

print("\n📈 Statistical Summary:")
print(df.describe())

print("\n🎯 Class Distribution:")
class_counts = df['species_name'].value_counts()
for species, count in class_counts.items():
    print(f"  {species}: {count} samples ({count/len(df)*100:.1f}%)")

# ============================================================================
# 3. VISUAL EXPLORATION OF THE DATA
# ============================================================================
print("\n" + "=" * 70)
print("VISUALIZING THE DATASET")
print("=" * 70)

# Create a separate figure for scatter plots
fig1, axes1 = plt.subplots(2, 3, figsize=(15, 10))
fig1.suptitle('Iris Dataset - Feature Analysis', fontsize=16, fontweight='bold')

# 3.1 Sepal Length vs Sepal Width
ax1 = axes1[0, 0]
colors = ['red', 'green', 'blue']
for species_id, species_name in enumerate(iris.target_names):
    species_data = df[df['species'] == species_id]
    ax1.scatter(species_data['sepal length (cm)'], 
               species_data['sepal width (cm)'], 
               alpha=0.7, edgecolors='k', 
               label=species_name, s=50, c=colors[species_id])
ax1.set_xlabel('Sepal Length (cm)', fontsize=10)
ax1.set_ylabel('Sepal Width (cm)', fontsize=10)
ax1.set_title('Sepal Length vs Width', fontsize=12, fontweight='bold')
ax1.legend(title="Species", fontsize=9)
ax1.grid(True, alpha=0.3)

# 3.2 Petal Length vs Petal Width
ax2 = axes1[0, 1]
for species_id, species_name in enumerate(iris.target_names):
    species_data = df[df['species'] == species_id]
    ax2.scatter(species_data['petal length (cm)'], 
               species_data['petal width (cm)'], 
               alpha=0.7, edgecolors='k', 
               label=species_name, s=50, c=colors[species_id])
ax2.set_xlabel('Petal Length (cm)', fontsize=10)
ax2.set_ylabel('Petal Width (cm)', fontsize=10)
ax2.set_title('Petal Length vs Width', fontsize=12, fontweight='bold')
ax2.legend(title="Species", fontsize=9)
ax2.grid(True, alpha=0.3)

# 3.3 Box plots for each feature
ax3 = axes1[0, 2]
df_melted = df.melt(id_vars=['species_name'], 
                   value_vars=iris.feature_names,
                   var_name='feature', 
                   value_name='value')
sns.boxplot(x='feature', y='value', hue='species_name', data=df_melted, ax=ax3)
ax3.set_title('Feature Distribution by Species', fontsize=12, fontweight='bold')
ax3.set_xlabel('')
ax3.set_ylabel('Value (cm)', fontsize=10)
ax3.tick_params(axis='x', rotation=45)
ax3.legend(fontsize=9, title="Species")
ax3.grid(True, alpha=0.3)

# 3.4 Histograms for each feature (in a new figure)
fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))
fig2.suptitle('Iris Dataset - Feature Distributions', fontsize=16, fontweight='bold')

features = iris.feature_names
colors_hist = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # Different colors for histograms

for i, feature in enumerate(features):
    row = i // 2
    col = i % 2
    ax = axes2[row, col]
    
    # Plot histogram for each species
    for species_id, species_name in enumerate(iris.target_names):
        species_data = df[df['species'] == species_id][feature]
        ax.hist(species_data, alpha=0.6, label=species_name, bins=12, 
                edgecolor='black', color=colors_hist[species_id])
    
    ax.set_xlabel(feature, fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_title(f'Distribution of {feature}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

# Empty subplot (since we have 4 plots in 2x2 grid)
axes2[1, 1].axis('off')

plt.tight_layout()
plt.show()

# 3.5 Correlation Heatmap
print("\n📈 Creating Correlation Heatmap...")
plt.figure(figsize=(8, 6))
correlation_matrix = df[iris.feature_names].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, fmt='.2f')
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================================
# 4. DATA PREPARATION AND SPLITTING
# ============================================================================
print("\n" + "=" * 70)
print("DATA PREPARATION")
print("=" * 70)

# Prepare features (X) and target (y)
X = df.drop(['species', 'species_name'], axis=1)
y = df['species']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Data split and scaled successfully!")
print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Number of features: {X_train.shape[1]}")

print("\n📊 Class distribution in training set:")
train_counts = pd.Series(y_train).value_counts().sort_index()
for idx, count in train_counts.items():
    print(f"  {iris.target_names[idx]}: {count} samples")

print("\n📊 Class distribution in test set:")
test_counts = pd.Series(y_test).value_counts().sort_index()
for idx, count in test_counts.items():
    print(f"  {iris.target_names[idx]}: {count} samples")

# ============================================================================
# 5. TRAIN MULTIPLE CLASSIFIERS
# ============================================================================
print("\n" + "=" * 70)
print("TRAINING CLASSIFICATION MODELS")
print("=" * 70)

# Initialize classifiers
classifiers = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=200),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=3)
}

# Dictionary to store results
results = {}

# Train and evaluate each classifier
for name, clf in classifiers.items():
    print(f"\n{'━' * 40}")
    print(f"🚀 Training {name}")
    print('━' * 40)
    
    # Train the classifier
    clf.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred_train = clf.predict(X_train_scaled)
    y_pred_test = clf.predict(X_test_scaled)
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    precision = precision_score(y_test, y_pred_test, average='weighted')
    recall = recall_score(y_test, y_pred_test, average='weighted')
    f1 = f1_score(y_test, y_pred_test, average='weighted')
    
    # Store results
    results[name] = {
        'classifier': clf,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    # Print results
    print(f"📈 Training Accuracy:   {train_accuracy:.4f}")
    print(f"🧪 Test Accuracy:       {test_accuracy:.4f}")
    print(f"🎯 Precision:           {precision:.4f}")
    print(f"↩️  Recall:              {recall:.4f}")
    print(f"⚖️  F1-Score:            {f1:.4f}")

# ============================================================================
# 6. MODEL EVALUATION AND COMPARISON
# ============================================================================
print("\n" + "=" * 70)
print("MODEL EVALUATION AND COMPARISON")
print("=" * 70)

# Create comparison plot - now with 4 subplots (1 row, 4 columns)
fig3, axes3 = plt.subplots(1, 4, figsize=(20, 5))
fig3.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

# 6.1 Accuracy comparison bar plot (first subplot)
ax_bar = axes3[0]
metrics_df = pd.DataFrame({
    'Classifier': list(results.keys()),
    'Test Accuracy': [results[name]['test_accuracy'] for name in results.keys()],
    'Training Accuracy': [results[name]['train_accuracy'] for name in results.keys()]
})

metrics_melted = metrics_df.melt(id_vars='Classifier', 
                                value_vars=['Test Accuracy', 'Training Accuracy'],
                                var_name='Dataset', 
                                value_name='Accuracy')

sns.barplot(x='Classifier', y='Accuracy', hue='Dataset', data=metrics_melted, ax=ax_bar)
ax_bar.set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
ax_bar.set_ylabel('Accuracy', fontsize=12)
ax_bar.set_ylim(0.8, 1.05)
ax_bar.tick_params(axis='x', rotation=15)
ax_bar.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for container in ax_bar.containers:
    for bar in container:
        height = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)

# 6.2 Confusion matrices for each classifier (next 3 subplots)
for idx, (name, result) in enumerate(results.items()):
    cm = confusion_matrix(y_test, result['y_pred_test'])
    
    # Use axes3[idx+1] since axes3[0] is the bar plot
    ax_cm = axes3[idx+1]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=iris.target_names, 
                yticklabels=iris.target_names,
                cbar=True, ax=ax_cm)
    ax_cm.set_title(f'{name} - Confusion Matrix', fontsize=14, fontweight='bold')
    ax_cm.set_xlabel('Predicted', fontsize=12)
    ax_cm.set_ylabel('Actual', fontsize=12)

plt.tight_layout()
plt.show()

# 6.3 Detailed classification reports
print("\n📋 DETAILED CLASSIFICATION REPORTS")
print("-" * 50)

for name, result in results.items():
    print(f"\n🔹 {name}:")
    print("-" * 30)
    print(classification_report(y_test, result['y_pred_test'], 
                               target_names=iris.target_names))

# ============================================================================
# 7. FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 70)

# Get Decision Tree for feature importance
if 'Decision Tree' in results:
    dt_classifier = results['Decision Tree']['classifier']
    
    # Get feature importance
    feature_importance = dt_classifier.feature_importances_
    feature_names = iris.feature_names
    
    # Create DataFrame for feature importance
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=True)  # Sort for horizontal bar plot
    
    print("\n📊 Feature Importance from Decision Tree:")
    print(importance_df.to_string(index=False))
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    bars = plt.barh(importance_df['Feature'], importance_df['Importance'], 
                   color='skyblue', edgecolor='black')
    
    plt.xlabel('Importance Score', fontsize=12)
    plt.title('Feature Importance - Decision Tree', fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (importance, bar) in enumerate(zip(importance_df['Importance'], bars)):
        plt.text(importance + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{importance:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# 8. MAKE PREDICTIONS ON NEW DATA
# ============================================================================
print("\n" + "=" * 70)
print("MAKING PREDICTIONS ON NEW DATA")
print("=" * 70)

# Create sample data for prediction
sample_data = np.array([
    # [sepal_length, sepal_width, petal_length, petal_width]
    [5.1, 3.5, 1.4, 0.2],   # Setosa (small petals)
    [6.0, 2.9, 4.5, 1.5],   # Versicolor (medium petals)
    [7.2, 3.0, 5.8, 2.1],   # Virginica (large petals)
    [5.5, 2.6, 4.4, 1.2],   # Likely Versicolor
    [6.7, 3.1, 5.6, 2.4]    # Likely Virginica
])

# Scale the sample data
sample_scaled = scaler.transform(sample_data)

print("\n🔮 Making predictions on 5 sample flowers:")
print("-" * 50)
print("Sample data format: [sepal_len, sepal_wid, petal_len, petal_wid]")
print()

for name, result in results.items():
    predictions = result['classifier'].predict(sample_scaled)
    predicted_names = [iris.target_names[p] for p in predictions]
    
    print(f"\n📌 {name} Predictions:")
    print("-" * 30)
    for i, (data, pred) in enumerate(zip(sample_data, predicted_names)):
        print(f"  Sample {i+1}: {data} → {pred}")

# ============================================================================
# 9. FINAL SUMMARY AND RESULTS
# ============================================================================
print("\n" + "=" * 70)
print("FINAL PROJECT SUMMARY")
print("=" * 70)

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['test_accuracy'])
best_model = results[best_model_name]

print(f"\n🏆 BEST PERFORMING MODEL: {best_model_name}")
print(f"   Test Accuracy: {best_model['test_accuracy']:.4f}")
print(f"   F1-Score: {best_model['f1']:.4f}")

# Create summary table
print("\n📊 PERFORMANCE SUMMARY OF ALL MODELS:")
print("-" * 70)
print(f"{'Model':<25} {'Test Acc':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 70)

for name, result in results.items():
    print(f"{name:<25} {result['test_accuracy']:<12.4f} {result['precision']:<12.4f} "
          f"{result['recall']:<12.4f} {result['f1']:<12.4f}")

print("\n" + "=" * 70)
print("PROJECT INSIGHTS AND LEARNINGS")
print("=" * 70)

print("\n💡 KEY INSIGHTS:")
insights = [
    "1. 📏 The Iris dataset has 4 numerical features and 3 balanced classes",
    "2. 🌸 Setosa is easily separable from the other two species",
    "3. 🔄 Versicolor and Virginica have some overlap in feature space",
    "4. 📊 Petal measurements are more discriminative than sepal measurements",
    "5. 🎯 All models achieve >90% accuracy, showing the dataset is 'easy'",
    "6. 🌳 Decision Trees provide interpretable feature importance"
]

for insight in insights:
    print(insight)

print("\n🛠️ SKILLS GAINED FROM THIS PROJECT:")
skills = [
    "✓ Data loading and exploration from scikit-learn",
    "✓ Data visualization with Matplotlib and Seaborn",
    "✓ Feature scaling and data preprocessing",
    "✓ Implementing multiple classification algorithms",
    "✓ Model evaluation using accuracy, precision, recall, F1",
    "✓ Creating and interpreting confusion matrices",
    "✓ Feature importance analysis",
    "✓ Making predictions on new data"
]

for skill in skills:
    print(skill)

print("\n" + "=" * 70)
print("🎉 PROJECT COMPLETED SUCCESSFULLY! 🎉")
print("=" * 70)

# Wait for user to close plots
print("\n📝 Note: Close all plot windows to end the program.")