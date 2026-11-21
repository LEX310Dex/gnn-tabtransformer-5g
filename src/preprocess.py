import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import sys
from pathlib import Path as _P
import os as _os
_os.chdir(_P(__file__).resolve().parent.parent)  # run relative to repo root

class DataPreprocessor:
    def __init__(self, dataset_path):
        """
        dataset_path: Path to 5Gdataset-master/5G-production-dataset
        """
        self.dataset_path = dataset_path
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_all_csv_files(self):
        """Load all CSV files from Download/Static and Download/Driving folders"""
        all_data = []
        
        # Define paths to check
        folders = [
            os.path.join(self.dataset_path, 'Download', 'Static'),
            os.path.join(self.dataset_path, 'Download', 'Driving')
        ]
        
        for folder in folders:
            if os.path.exists(folder):
                csv_files = [f for f in os.listdir(folder) if f.endswith('.csv')]
                print(f"Found {len(csv_files)} files in {folder}")
                
                for csv_file in csv_files:
                    file_path = os.path.join(folder, csv_file)
                    try:
                        df = pd.read_csv(file_path)
                        # Add source info
                        df['source_file'] = csv_file
                        df['mobility_type'] = 'Static' if 'Static' in folder else 'Driving'
                        all_data.append(df)
                        print(f"  ✓ Loaded {csv_file}: {len(df)} rows")
                    except Exception as e:
                        print(f"  ✗ Error loading {csv_file}: {e}")
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\n✓ Total combined rows: {len(combined_df)}")
        return combined_df
    
    def clean_data(self, df):
        """Clean and handle missing values"""
        print("\n=== Data Cleaning ===")
        print(f"Initial shape: {df.shape}")
        
        # Convert numerical columns, replacing invalid values with NaN
        numerical_cols = ['RSRP', 'RSRQ', 'SNR', 'RSSI', 'DL_bitrate', 'UL_bitrate', 'CQI', 'Speed']
        for col in numerical_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Drop rows with missing critical values (RSRP, RSRQ, Location)
        critical_cols = ['RSRP', 'RSRQ', 'Longitude', 'Latitude']
        df = df.dropna(subset=critical_cols)
        print(f"After dropping missing critical cols: {df.shape}")
        
        # Fill missing numerical values with median
        for col in ['SNR', 'RSSI', 'DL_bitrate', 'UL_bitrate', 'CQI', 'Speed']:
            if col in df.columns:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # Fill missing categorical with 'Unknown'
        categorical_cols = ['CellID', 'Operatorname', 'NetworkMode']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown')
        
        # Remove outliers (RSRP should be between -140 and -40 dBm)
        df = df[(df['RSRP'] >= -140) & (df['RSRP'] <= -40)]
        # RSRQ should be between -20 and -3 dB
        df = df[(df['RSRQ'] >= -20) & (df['RSRQ'] <= -3)]
        
        print(f"After outlier removal: {df.shape}")
        return df
    
    def engineer_features(self, df):
        """Create additional features"""
        print("\n=== Feature Engineering ===")
        
        # Signal quality categories (target for classification)
        def categorize_signal(rsrp):
            if rsrp >= -80:
                return 'Excellent'
            elif rsrp >= -90:
                return 'Good'
            elif rsrp >= -100:
                return 'Fair'
            else:
                return 'Poor'
        
        df['signal_quality'] = df['RSRP'].apply(categorize_signal)
        
        # Distance feature (from a reference point - first location)
        ref_lat, ref_lon = df['Latitude'].iloc[0], df['Longitude'].iloc[0]
        df['distance_from_ref'] = np.sqrt(
            (df['Latitude'] - ref_lat)**2 + (df['Longitude'] - ref_lon)**2
        ) * 111  # Approximate km conversion
        
        # Time features
        if 'Timestamp' in df.columns:
            try:
                # Handle format like "2019.12.16_13.40.04"
                df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%Y.%m.%d_%H.%M.%S', errors='coerce')
                df['hour'] = df['Timestamp'].dt.hour
                df['day_of_week'] = df['Timestamp'].dt.dayofweek
            except:
                print("  ⚠ Could not parse Timestamp, skipping time features")
        
        print(f"✓ Created features: signal_quality, distance_from_ref")
        return df
    
    def encode_categorical(self, df):
        """Encode categorical variables"""
        print("\n=== Encoding Categorical Features ===")
        
        categorical_cols = ['CellID', 'Operatorname', 'NetworkMode', 
                           'signal_quality', 'mobility_type']
        
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                print(f"  ✓ Encoded {col}: {len(le.classes_)} unique values")
        
        return df
    
    def normalize_features(self, df):
        """Normalize numerical features"""
        print("\n=== Normalizing Features ===")
        
        numerical_cols = ['RSRP', 'RSRQ', 'SNR', 'RSSI', 'DL_bitrate', 
                         'UL_bitrate', 'CQI', 'Speed', 'distance_from_ref']
        
        cols_to_normalize = [col for col in numerical_cols if col in df.columns]
        
        df[cols_to_normalize] = self.scaler.fit_transform(df[cols_to_normalize])
        print(f"  ✓ Normalized {len(cols_to_normalize)} features")
        
        return df
    
    def prepare_final_dataset(self, df):
        """Select final features for modeling"""
        print("\n=== Preparing Final Dataset ===")
        
        # Features for TabTransformer (tabular)
        tabular_features = [
            'RSRP', 'RSRQ', 'SNR', 'RSSI', 'CQI',
            'DL_bitrate', 'UL_bitrate', 'Speed',
            'CellID_encoded', 'NetworkMode_encoded', 
            'mobility_type_encoded', 'distance_from_ref'
        ]
        
        # Features for GNN (spatial)
        spatial_features = ['Longitude', 'Latitude', 'CellID_encoded']
        
        # Target variable
        target = 'RSRP'  # Regression task
        target_class = 'signal_quality_encoded'  # Classification task
        
        # Filter existing columns
        tabular_features = [col for col in tabular_features if col in df.columns]
        spatial_features = [col for col in spatial_features if col in df.columns]
        
        print(f"  Tabular features: {len(tabular_features)}")
        print(f"  Spatial features: {len(spatial_features)}")
        
        return df, tabular_features, spatial_features, target, target_class
    
    def save_processed_data(self, df, output_dir='data/processed'):
        """Save processed data and metadata"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save main dataset
        df.to_csv(os.path.join(output_dir, 'processed_5g_data.csv'), index=False)
        print(f"\n✓ Saved processed data to {output_dir}/processed_5g_data.csv")
        
        # Save scaler
        with open(os.path.join(output_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save label encoders
        with open(os.path.join(output_dir, 'label_encoders.pkl'), 'wb') as f:
            pickle.dump(self.label_encoders, f)
        
        print(f"✓ Saved preprocessing objects")
        
    def run_full_pipeline(self):
        """Execute complete preprocessing pipeline"""
        print("="*60)
        print("5G DATASET PREPROCESSING PIPELINE")
        print("="*60)
        
        # Step 1: Load data
        df = self.load_all_csv_files()
        
        # Step 2: Clean data
        df = self.clean_data(df)
        
        # Step 3: Feature engineering
        df = self.engineer_features(df)
        
        # Step 4: Encode categorical
        df = self.encode_categorical(df)
        
        # Step 5: Normalize
        df = self.normalize_features(df)
        
        # Step 6: Prepare final dataset
        df, tab_features, spatial_features, target, target_class = self.prepare_final_dataset(df)
        
        # Step 7: Save
        self.save_processed_data(df)
        
        print("\n" + "="*60)
        print("✓ PREPROCESSING COMPLETE!")
        print("="*60)
        print(f"Final dataset shape: {df.shape}")
        print(f"Tabular features: {len(tab_features)}")
        print(f"Spatial features: {len(spatial_features)}")
        print(f"\nNext step: Build GNN + TabTransformer model")
        
        return df


# ==== USAGE ====
if __name__ == "__main__":
    # Update this path to your dataset location
    # Usage: python src/preprocess.py <path to 5Gdataset-master/5G-production-dataset>
    DATASET_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/5G-production-dataset"
    
    preprocessor = DataPreprocessor(DATASET_PATH)
    df = preprocessor.run_full_pipeline()
    
    # Display summary
    print("\n=== Dataset Summary ===")
    print(df.head())
    print("\n=== Feature Columns ===")
    print(df.columns.tolist())