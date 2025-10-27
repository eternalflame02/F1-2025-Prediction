"""
F1 Data Loader and Preparation Module
Downloads and prepares F1 datasets from GitHub repository
"""

import pandas as pd
import numpy as np
from pathlib import Path
import requests
from io import StringIO
import warnings
warnings.filterwarnings('ignore')


class F1DataLoader:
    """Load and prepare F1 datasets from GitHub"""
    
    BASE_URL = "https://raw.githubusercontent.com/toUpperCase78/formula1-datasets/master/"
    
    def __init__(self, data_dir="data"):
        """
        Initialize F1 Data Loader
        
        Parameters:
        -----------
        data_dir : str
            Directory to save downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.datasets = {
            'race_results_2024': None,
            'race_results_2025': None,
            'drivers_2024': None,
            'drivers_2025': None,
            'teams_2024': None,
            'qualifying_2024': None,
            'qualifying_2025': None,
            'sprint_results_2024': None,
            'sprint_results_2025': None,
            'calendar_2024': None
        }
    
    def download_dataset(self, filename):
        """
        Download a single CSV file from GitHub
        
        Parameters:
        -----------
        filename : str
            Name of the CSV file to download
            
        Returns:
        --------
        pd.DataFrame or None
        """
        try:
            url = f"{self.BASE_URL}{filename}"
            print(f"Downloading {filename}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            df = pd.read_csv(StringIO(response.text))
            print(f"✓ Successfully loaded {filename}: {len(df)} rows")
            return df
        
        except Exception as e:
            print(f"✗ Error loading {filename}: {str(e)}")
            return None
    
    def load_all_datasets(self):
        """
        Download all required F1 datasets from the toUpperCase78 repository
        
        Returns:
        --------
        dict : Dictionary containing all loaded datasets
        """
        files_to_load = {
            'race_results_2024': 'Formula1_2024season_raceResults.csv',
            'race_results_2025': 'Formula1_2025Season_RaceResults.csv',
            'drivers_2024': 'Formula1_2024season_drivers.csv',
            'teams_2024': 'Formula1_2024season_teams.csv',
            'qualifying_2024': 'Formula1_2024season_qualifyingResults.csv',
            'qualifying_2025': 'Formula1_2025Season_QualifyingResults.csv',
            'sprint_results_2024': 'Formula1_2024season_sprintResults.csv',
            'sprint_results_2025': 'Formula1_2025Season_SprintResults.csv',
            'calendar_2024': 'Formula1_2024season_calendar.csv'
        }
        
        print("=" * 60)
        print("Loading F1 Datasets from GitHub")
        print("=" * 60)
        
        # Load all datasets
        for key, filename in files_to_load.items():
            self.datasets[key] = self.download_dataset(filename)
            
            # Allow some datasets to be optional
            if self.datasets[key] is None and key not in ['sprint_results_2024', 'sprint_results_2025']:
                print(f"Warning: Could not load {filename}, continuing...")
        
        print("=" * 60)
        print("Datasets loaded successfully!")
        print("=" * 60)
        
        return self.datasets
    
    def filter_recent_seasons(self, years=[2024, 2025]):
        """
        Filter datasets for specific years (2024-2025) - already done via file selection
        
        Parameters:
        -----------
        years : list
            List of years to filter (informational only)
        """
        print(f"\nData already filtered for years: {years}")
        print("✓ Filtering complete!")
    
    def merge_datasets(self):
        """
        Merge all datasets into a comprehensive dataframe
        
        Returns:
        --------
        pd.DataFrame : Merged dataset with all relevant information
        """
        print("\nMerging datasets...")
        
        # Combine 2024 and 2025 race results
        df_2024 = self.datasets['race_results_2024'].copy() if self.datasets['race_results_2024'] is not None else pd.DataFrame()
        df_2025 = self.datasets['race_results_2025'].copy() if self.datasets['race_results_2025'] is not None else pd.DataFrame()
        
        # Add year column if not present
        if len(df_2024) > 0:
            if 'Year' not in df_2024.columns:
                df_2024['Year'] = 2024
            # Add Round column based on track order
            df_2024['Round'] = df_2024.groupby('Track').ngroup() + 1
        
        if len(df_2025) > 0:
            if 'Year' not in df_2025.columns:
                df_2025['Year'] = 2025
            # Add Round column based on track order
            df_2025['Round'] = df_2025.groupby('Track').ngroup() + 1
        
        # Combine race results
        df = pd.concat([df_2024, df_2025], ignore_index=True)
        
        # Remove duplicates - keep first occurrence
        before_dedup = len(df)
        dedup_cols = ['Year', 'Track', 'Driver', 'Position']
        df = df.drop_duplicates(subset=dedup_cols, keep='first')
        after_dedup = len(df)
        if before_dedup > after_dedup:
            print(f"  Removed {before_dedup - after_dedup} duplicate rows")
        
        # Merge with qualifying results
        if self.datasets['qualifying_2024'] is not None:
            qual_2024 = self.datasets['qualifying_2024'].copy()
            if 'Year' not in qual_2024.columns:
                qual_2024['Year'] = 2024
            qual_2024['Round'] = qual_2024.groupby('Track').ngroup() + 1 if 'Track' in qual_2024.columns else qual_2024.get('Round', None)
            qual_2024['Qualifying_Position'] = qual_2024.get('Position', qual_2024.get('Pos', None))
            
            # Merge on common columns
            merge_cols = ['Year', 'Driver']
            if 'Track' in df.columns and 'Track' in qual_2024.columns:
                merge_cols.append('Track')
            elif 'Round' in df.columns and 'Round' in qual_2024.columns:
                merge_cols.append('Round')
            
            if 'Driver Name' in df.columns and 'Driver' in qual_2024.columns:
                df.rename(columns={'Driver Name': 'Driver'}, inplace=True)
            
            if len(merge_cols) > 1:
                df = df.merge(
                    qual_2024[merge_cols + ['Qualifying_Position']].drop_duplicates(subset=merge_cols),
                    on=merge_cols,
                    how='left'
                )
        
        if self.datasets['qualifying_2025'] is not None:
            qual_2025 = self.datasets['qualifying_2025'].copy()
            if 'Year' not in qual_2025.columns:
                qual_2025['Year'] = 2025
            qual_2025['Round'] = qual_2025.groupby('Track').ngroup() + 1 if 'Track' in qual_2025.columns else qual_2025.get('Round', None)
            qual_2025['Qualifying_Position'] = qual_2025.get('Position', qual_2025.get('Pos', None))
            
            merge_cols = ['Year', 'Driver']
            if 'Track' in df.columns and 'Track' in qual_2025.columns:
                merge_cols.append('Track')
            elif 'Round' in df.columns and 'Round' in qual_2025.columns:
                merge_cols.append('Round')
            
            if len(merge_cols) > 1:
                # Merge for 2025 records only
                df_2025_mask = df['Year'] == 2025
                df_2025_data = df[df_2025_mask].copy()
                df_other = df[~df_2025_mask].copy()
                
                df_2025_data = df_2025_data.merge(
                    qual_2025[merge_cols + ['Qualifying_Position']].drop_duplicates(subset=merge_cols),
                    on=merge_cols,
                    how='left',
                    suffixes=('', '_2025')
                )
                
                # Use new qualifying position if old one doesn't exist
                if 'Qualifying_Position_2025' in df_2025_data.columns:
                    df_2025_data['Qualifying_Position'] = df_2025_data.get('Qualifying_Position', 
                                                                            df_2025_data['Qualifying_Position_2025'])
                    df_2025_data.drop(['Qualifying_Position_2025'], axis=1, inplace=True, errors='ignore')
                
                df = pd.concat([df_other, df_2025_data], ignore_index=True)
        
        # Add sprint results if available  
        for year, sprint_data in [(2024, self.datasets['sprint_results_2024']), 
                                   (2025, self.datasets['sprint_results_2025'])]:
            if sprint_data is not None:
                sprint_df = sprint_data.copy()
                if 'Year' not in sprint_df.columns:
                    sprint_df['Year'] = year
                sprint_df['Round'] = sprint_df.groupby('Track').ngroup() + 1 if 'Track' in sprint_df.columns else sprint_df.get('Round', None)
                sprint_df['Sprint_Position'] = sprint_df.get('Position', sprint_df.get('Pos', None))
                sprint_df['Sprint_Points'] = sprint_df.get('Points', sprint_df.get('Pts', 0))
                
                merge_cols = ['Year', 'Driver']
                if 'Track' in df.columns and 'Track' in sprint_df.columns:
                    merge_cols.append('Track')
                elif 'Round' in df.columns and 'Round' in sprint_df.columns:
                    merge_cols.append('Round')
                
                if len(merge_cols) > 1:
                    df = df.merge(
                        sprint_df[merge_cols + ['Sprint_Position', 'Sprint_Points']].drop_duplicates(subset=merge_cols),
                        on=merge_cols,
                        how='left',
                        suffixes=('', f'_{year}')
                    )
        
        # Clean up duplicate columns
        for col in df.columns:
            if '_2024' in col or '_2025' in col:
                base_col = col.replace('_2024', '').replace('_2025', '')
                if base_col in df.columns:
                    df[base_col] = df[base_col].fillna(df[col])
                    df.drop(col, axis=1, inplace=True)
        
        # Sort by year and round
        sort_cols = ['Year', 'Round', 'Position']
        df = df.sort_values(sort_cols).reset_index(drop=True)
        
        print(f"✓ Merged dataset created: {len(df)} rows, {len(df.columns)} columns")
        print(f"Columns: {', '.join(df.columns.tolist()[:10])}...")
        
        return df
    
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset to process
            
        Returns:
        --------
        pd.DataFrame : Processed dataset
        """
        print("\nHandling missing values...")
        
        # Report missing values
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        
        if len(missing) > 0:
            print("\nMissing values found:")
            for col, count in missing.items():
                pct = (count / len(df)) * 100
                print(f"  {col}: {count} ({pct:.2f}%)")
        
        # Fill numeric columns with appropriate values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Fill qualifying position with max+1 (DNS or DSQ)
        if 'qualifying_position' in df.columns:
            max_qual = df['qualifying_position'].max()
            df['qualifying_position'].fillna(max_qual + 1, inplace=True)
        
        # Fill sprint-related columns with 0 (did not participate)
        if 'sprint_position' in df.columns:
            df['sprint_position'].fillna(0, inplace=True)
        if 'sprint_points' in df.columns:
            df['sprint_points'].fillna(0, inplace=True)
        
        # Fill championship points with 0 for early season
        if 'championship_points' in df.columns:
            df['championship_points'].fillna(0, inplace=True)
        
        # Fill other numeric columns with median
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill categorical columns with 'Unknown'
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna('Unknown', inplace=True)
        
        print("✓ Missing values handled!")
        
        return df
    
    def prepare_data(self, years=[2024, 2025]):
        """
        Complete data preparation pipeline
        
        Parameters:
        -----------
        years : list
            Years to filter for analysis
            
        Returns:
        --------
        pd.DataFrame : Prepared dataset ready for feature engineering
        """
        print("\n" + "=" * 60)
        print("F1 DATA PREPARATION PIPELINE")
        print("=" * 60)
        
        # Load all datasets
        self.load_all_datasets()
        
        # Filter for recent seasons
        self.filter_recent_seasons(years)
        
        # Merge datasets
        df = self.merge_datasets()
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Save to CSV
        output_path = self.data_dir / 'f1_prepared_data.csv'
        df.to_csv(output_path, index=False)
        print(f"\n✓ Prepared data saved to: {output_path}")
        
        # Display summary statistics
        print("\n" + "=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)
        
        if 'Round' in df.columns:
            print(f"Total races: {df['Round'].nunique()}")
        if 'Driver' in df.columns:
            print(f"Total drivers: {df['Driver'].nunique()}")
        if 'Team' in df.columns or 'Constructor' in df.columns:
            team_col = 'Team' if 'Team' in df.columns else 'Constructor'
            print(f"Total teams: {df[team_col].nunique()}")
        if 'Year' in df.columns:
            print(f"Years: {sorted(df['Year'].unique())}")
        
        print(f"\nDataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        if 'Driver' in df.columns:
            print("\nTop 5 drivers by appearances:")
            print(df['Driver'].value_counts().head())
        
        print("\n" + "=" * 60)
        print("DATA PREPARATION COMPLETE!")
        print("=" * 60)
        
        return df


def main():
    """Main function to run data preparation"""
    loader = F1DataLoader(data_dir="data")
    df = loader.prepare_data(years=[2024, 2025])
    
    return df


if __name__ == "__main__":
    df = main()
