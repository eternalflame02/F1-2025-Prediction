"""
F1 Feature Engineering Module
Creates features for ML models including recent form, season stats, and circuit-specific features
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class F1FeatureEngineer:
    """Feature engineering for F1 race prediction"""
    
    def __init__(self, df):
        """
        Initialize Feature Engineer
        
        Parameters:
        -----------
        df : pd.DataFrame
            Prepared F1 dataset
        """
        self.df = df.copy()
        
        # Convert Position to numeric
        self.df['Position'] = pd.to_numeric(self.df['Position'], errors='coerce')
        
        # Convert Points to numeric
        if 'Points' in self.df.columns:
            self.df['Points'] = pd.to_numeric(self.df['Points'], errors='coerce').fillna(0)
        
        # Convert Qualifying_Position to numeric
        if 'Qualifying_Position' in self.df.columns:
            self.df['Qualifying_Position'] = pd.to_numeric(self.df['Qualifying_Position'], errors='coerce')
        
        self.features_df = None
    
    def create_race_identifier(self):
        """Create unique race identifier combining year and round"""
        print("Creating race identifiers...")
        
        # Create race ID
        if 'Year' in self.df.columns and 'Round' in self.df.columns:
            self.df['RaceID'] = self.df['Year'].astype(str) + '_R' + self.df['Round'].astype(str)
        elif 'Track' in self.df.columns and 'Year' in self.df.columns:
            # Group by track and year to create race ID
            self.df['RaceID'] = self.df['Year'].astype(str) + '_' + self.df['Track'].str.replace(' ', '_')
        
        print("✓ Race identifiers created")
    
    def calculate_recent_form(self, n_races=5):
        """
        Calculate recent form metrics for each driver
        
        Parameters:
        -----------
        n_races : int
            Number of recent races to consider
        
        Returns:
        --------
        pd.DataFrame : DataFrame with recent form features
        """
        print(f"\nCalculating recent form (last {n_races} races)...")
        
        # Ensure we have a race identifier
        if 'RaceID' not in self.df.columns:
            self.create_race_identifier()
        
        # Sort by driver and race
        df_sorted = self.df.sort_values(['Driver', 'Year', 'Round']).copy()
        
        features = []
        
        for driver in df_sorted['Driver'].unique():
            driver_data = df_sorted[df_sorted['Driver'] == driver].copy()
            
            for idx, row in driver_data.iterrows():
                # Get previous races for this driver
                prev_races = driver_data[driver_data.index < idx].tail(n_races)
                
                if len(prev_races) == 0:
                    # First races - use default values
                    form_dict = {
                        'Driver': driver,
                        'RaceID': row['RaceID'],
                        f'avg_position_last_{n_races}': 10.0,  # Mid-grid default
                        f'avg_points_last_{n_races}': 2.0,
                        f'podium_rate_last_{n_races}': 0.0,
                        f'win_rate_last_{n_races}': 0.0,
                        f'dnf_rate_last_{n_races}': 0.0,
                        f'races_completed': 0
                    }
                else:
                    # Calculate metrics from previous races
                    positions = prev_races['Position'].values
                    points = prev_races['Points'].values
                    
                    # Podiums (top 3)
                    podiums = (positions <= 3).sum()
                    wins = (positions == 1).sum()
                    
                    # DNFs (Did Not Finish) - check if Time/Retired contains text
                    if 'Time/Retired' in prev_races.columns:
                        dnfs = prev_races['Time/Retired'].str.contains('Lap|DNF|DNS|DSQ|Accident|Collision', 
                                                                        case=False, na=False).sum()
                    else:
                        dnfs = 0
                    
                    form_dict = {
                        'Driver': driver,
                        'RaceID': row['RaceID'],
                        f'avg_position_last_{n_races}': positions.mean(),
                        f'avg_points_last_{n_races}': points.mean(),
                        f'podium_rate_last_{n_races}': podiums / len(prev_races),
                        f'win_rate_last_{n_races}': wins / len(prev_races),
                        f'dnf_rate_last_{n_races}': dnfs / len(prev_races),
                        f'races_completed': len(prev_races)
                    }
                
                features.append(form_dict)
        
        form_df = pd.DataFrame(features)
        print(f"✓ Recent form calculated for {len(form_df)} driver-race combinations")
        
        return form_df
    
    def calculate_weighted_recent_form(self):
        """
        Calculate weighted recent form (last 3 races = 50%, next 2 = 30%, earlier = 20%)
        
        Returns:
        --------
        pd.DataFrame : DataFrame with weighted form features
        """
        print("\nCalculating weighted recent form...")
        
        if 'RaceID' not in self.df.columns:
            self.create_race_identifier()
        
        df_sorted = self.df.sort_values(['Driver', 'Year', 'Round']).copy()
        
        features = []
        
        for driver in df_sorted['Driver'].unique():
            driver_data = df_sorted[df_sorted['Driver'] == driver].copy()
            
            for idx, row in driver_data.iterrows():
                # Get all previous races
                prev_races = driver_data[driver_data.index < idx]
                
                if len(prev_races) == 0:
                    weighted_score = 0.0
                else:
                    # Get last 8 races
                    last_races = prev_races.tail(8)
                    positions = last_races['Position'].values
                    
                    # Assign weights
                    weights = []
                    if len(positions) >= 3:
                        weights.extend([0.5/3] * 3)  # Last 3: 50% total
                        if len(positions) >= 5:
                            weights.extend([0.3/2] * 2)  # Next 2: 30% total
                            if len(positions) > 5:
                                remaining = len(positions) - 5
                                weights.extend([0.2/remaining] * remaining)  # Earlier: 20% total
                        elif len(positions) > 3:
                            remaining = len(positions) - 3
                            weights.extend([0.5/remaining] * remaining)
                    else:
                        weights = [1.0/len(positions)] * len(positions)
                    
                    # Reverse order (most recent first)
                    positions = positions[::-1]
                    weights = weights[:len(positions)]
                    
                    # Calculate weighted score (lower is better for positions)
                    # Convert to points-like score: 1st = 25, 2nd = 18, etc.
                    position_scores = np.array([max(0, 26 - p) for p in positions])
                    weighted_score = np.average(position_scores, weights=weights)
                
                features.append({
                    'Driver': driver,
                    'RaceID': row['RaceID'],
                    'weighted_form_score': weighted_score
                })
        
        weighted_form_df = pd.DataFrame(features)
        print(f"✓ Weighted form calculated for {len(weighted_form_df)} driver-race combinations")
        
        return weighted_form_df
    
    def calculate_season_statistics(self):
        """
        Calculate cumulative season statistics for each driver at each race
        
        Returns:
        --------
        pd.DataFrame : DataFrame with season statistics
        """
        print("\nCalculating season statistics...")
        
        if 'RaceID' not in self.df.columns:
            self.create_race_identifier()
        
        df_sorted = self.df.sort_values(['Year', 'Driver', 'Round']).copy()
        
        features = []
        
        for year in df_sorted['Year'].unique():
            year_data = df_sorted[df_sorted['Year'] == year]
            
            for driver in year_data['Driver'].unique():
                driver_year_data = year_data[year_data['Driver'] == driver].copy()
                
                cumulative_points = 0
                cumulative_wins = 0
                cumulative_podiums = 0
                races_so_far = 0
                
                for idx, row in driver_year_data.iterrows():
                    # Add current race stats
                    cumulative_points += row['Points']
                    if row['Position'] == 1:
                        cumulative_wins += 1
                    if row['Position'] <= 3:
                        cumulative_podiums += 1
                    races_so_far += 1
                    
                    # Calculate averages
                    features.append({
                        'Driver': driver,
                        'RaceID': row['RaceID'],
                        'Year': year,
                        'season_points': cumulative_points,
                        'season_wins': cumulative_wins,
                        'season_podiums': cumulative_podiums,
                        'season_races': races_so_far,
                        'season_avg_points': cumulative_points / races_so_far,
                        'season_win_rate': cumulative_wins / races_so_far,
                        'season_podium_rate': cumulative_podiums / races_so_far
                    })
        
        season_stats_df = pd.DataFrame(features)
        print(f"✓ Season statistics calculated for {len(season_stats_df)} driver-race combinations")
        
        return season_stats_df
    
    def calculate_qualifying_features(self):
        """
        Calculate qualifying-related features
        
        Returns:
        --------
        pd.DataFrame : DataFrame with qualifying features
        """
        print("\nCalculating qualifying features...")
        
        if 'RaceID' not in self.df.columns:
            self.create_race_identifier()
        
        if 'Qualifying_Position' not in self.df.columns:
            print("  Warning: No qualifying data available")
            return pd.DataFrame()
        
        df_sorted = self.df.sort_values(['Driver', 'Year', 'Round']).copy()
        
        features = []
        
        for driver in df_sorted['Driver'].unique():
            driver_data = df_sorted[df_sorted['Driver'] == driver].copy()
            
            for idx, row in driver_data.iterrows():
                # Get previous races
                prev_races = driver_data[driver_data.index < idx].tail(5)
                
                if len(prev_races) == 0:
                    avg_qual = 10.0
                else:
                    avg_qual = prev_races['Qualifying_Position'].mean()
                
                features.append({
                    'Driver': driver,
                    'RaceID': row['RaceID'],
                    'current_qual_position': row['Qualifying_Position'],
                    'avg_qual_position_last_5': avg_qual
                })
        
        qual_features_df = pd.DataFrame(features)
        print(f"✓ Qualifying features calculated for {len(qual_features_df)} driver-race combinations")
        
        return qual_features_df
    
    def calculate_constructor_features(self):
        """
        Calculate constructor (team) performance features
        
        Returns:
        --------
        pd.DataFrame : DataFrame with constructor features
        """
        print("\nCalculating constructor features...")
        
        if 'RaceID' not in self.df.columns:
            self.create_race_identifier()
        
        df_sorted = self.df.sort_values(['Team', 'Year', 'Round']).copy()
        
        features = []
        
        for team in df_sorted['Team'].unique():
            team_data = df_sorted[df_sorted['Team'] == team].copy()
            
            for race_id in team_data['RaceID'].unique():
                race_data = team_data[team_data['RaceID'] == race_id]
                
                # Get previous races for this team
                prev_races = team_data[team_data['RaceID'] < race_id].tail(10)
                
                if len(prev_races) == 0:
                    features_dict = {
                        'Team': team,
                        'RaceID': race_id,
                        'team_avg_points_last_5': 5.0,
                        'team_avg_position_last_5': 10.0,
                        'team_dnf_rate': 0.1
                    }
                else:
                    points = prev_races['Points'].mean()
                    positions = prev_races['Position'].mean()
                    
                    # DNF rate
                    if 'Time/Retired' in prev_races.columns:
                        dnfs = prev_races['Time/Retired'].str.contains('Lap|DNF|DNS|DSQ|Accident|Collision',
                                                                        case=False, na=False).sum()
                        dnf_rate = dnfs / len(prev_races)
                    else:
                        dnf_rate = 0.0
                    
                    features_dict = {
                        'Team': team,
                        'RaceID': race_id,
                        'team_avg_points_last_5': points,
                        'team_avg_position_last_5': positions,
                        'team_dnf_rate': dnf_rate
                    }
                
                features.append(features_dict)
        
        team_features_df = pd.DataFrame(features)
        print(f"✓ Constructor features calculated for {len(team_features_df)} team-race combinations")
        
        return team_features_df
    
    def calculate_circuit_features(self):
        """
        Calculate circuit-specific performance features
        
        Returns:
        --------
        pd.DataFrame : DataFrame with circuit features
        """
        print("\nCalculating circuit-specific features...")
        
        if 'RaceID' not in self.df.columns:
            self.create_race_identifier()
        
        if 'Track' not in self.df.columns:
            print("  Warning: No track data available")
            return pd.DataFrame()
        
        df_sorted = self.df.sort_values(['Driver', 'Year', 'Track']).copy()
        
        features = []
        
        for driver in df_sorted['Driver'].unique():
            driver_data = df_sorted[df_sorted['Driver'] == driver].copy()
            
            for track in driver_data['Track'].unique():
                track_data = driver_data[driver_data['Track'] == track]
                
                for idx, row in track_data.iterrows():
                    # Get previous races at this track
                    prev_track_races = track_data[track_data.index < idx]
                    
                    if len(prev_track_races) == 0:
                        avg_position = 10.0
                        best_position = 20
                    else:
                        avg_position = prev_track_races['Position'].mean()
                        best_position = prev_track_races['Position'].min()
                    
                    features.append({
                        'Driver': driver,
                        'RaceID': row['RaceID'],
                        'Track': track,
                        'track_avg_position': avg_position,
                        'track_best_position': best_position,
                        'track_experience': len(prev_track_races)
                    })
        
        circuit_features_df = pd.DataFrame(features)
        print(f"✓ Circuit features calculated for {len(circuit_features_df)} driver-track combinations")
        
        return circuit_features_df
    
    def create_all_features(self):
        """
        Create all features and merge into a single DataFrame
        
        Returns:
        --------
        pd.DataFrame : Complete feature set
        """
        print("\n" + "=" * 60)
        print("CREATING ALL FEATURES")
        print("=" * 60)
        
        # Create race identifier
        self.create_race_identifier()
        
        # Calculate all feature sets
        recent_form = self.calculate_recent_form(n_races=5)
        weighted_form = self.calculate_weighted_recent_form()
        season_stats = self.calculate_season_statistics()
        qual_features = self.calculate_qualifying_features()
        constructor_features = self.calculate_constructor_features()
        circuit_features = self.calculate_circuit_features()
        
        # Start with base data
        base_cols = ['Driver', 'RaceID', 'Track', 'Position', 'Points', 'Team', 'Year', 'Round']
        if 'Qualifying_Position' in self.df.columns:
            base_cols.append('Qualifying_Position')
        
        features_df = self.df[base_cols].copy()
        
        # Merge all feature sets
        merge_on = ['Driver', 'RaceID']
        
        if len(recent_form) > 0:
            features_df = features_df.merge(recent_form, on=merge_on, how='left')
        
        if len(weighted_form) > 0:
            features_df = features_df.merge(weighted_form, on=merge_on, how='left')
        
        if len(season_stats) > 0:
            features_df = features_df.merge(season_stats[season_stats.columns.difference(['Year'])],
                                           on=merge_on, how='left')
        
        if len(qual_features) > 0:
            features_df = features_df.merge(qual_features, on=merge_on, how='left')
        
        if len(constructor_features) > 0:
            features_df = features_df.merge(constructor_features, on=['Team', 'RaceID'], how='left')
        
        if len(circuit_features) > 0:
            features_df = features_df.merge(circuit_features, on=['Driver', 'RaceID', 'Track'], how='left')
        
        # Fill any remaining NaN values
        features_df.fillna(features_df.median(numeric_only=True), inplace=True)
        
        self.features_df = features_df
        
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING COMPLETE")
        print("=" * 60)
        print(f"Total features created: {len(features_df.columns)}")
        print(f"Total records: {len(features_df)}")
        print(f"\nFeature columns: {list(features_df.columns)}")
        
        return features_df
    
    def save_features(self, filepath='data/f1_features.csv'):
        """
        Save engineered features to CSV
        
        Parameters:
        -----------
        filepath : str
            Path to save features
        """
        if self.features_df is not None:
            self.features_df.to_csv(filepath, index=False)
            print(f"\n✓ Features saved to: {filepath}")
        else:
            print("Error: No features to save. Run create_all_features() first.")


def main():
    """Main function to run feature engineering"""
    # Load prepared data
    df = pd.read_csv('data/f1_prepared_data.csv')
    
    # Initialize feature engineer
    engineer = F1FeatureEngineer(df)
    
    # Create all features
    features_df = engineer.create_all_features()
    
    # Save features
    engineer.save_features('data/f1_features.csv')
    
    return features_df


if __name__ == "__main__":
    features_df = main()
