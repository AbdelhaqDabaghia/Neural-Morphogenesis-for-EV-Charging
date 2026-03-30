"""
Data Fetcher — ACN-Data, ENTSO-E, PVGIS
Real-world data acquisition for Neural Morphogenesis training.
"""

import requests
import json
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import boto3
from datetime import datetime
import pytz


S3_BUCKET = 'enertef-datalake-raw'
s3 = boto3.client('s3')


# ═══════════════════════════════════════════════════════════════
# 1. ACN-Data (Caltech) — Real EV Charging Sessions
# ═══════════════════════════════════════════════════════════════

def fetch_acn_data(api_token, sites=None, periods=None):
    """
    Fetch real EV charging sessions from ACN-Data (Caltech).
    
    Args:
        api_token: ACN-Data API token
        sites: list of sites to fetch from (default: caltech, jpl)
        periods: list of (start, end, label) tuples
    
    Returns:
        DataFrame with clean session data
    """
    from acnportal import acndata
    
    if sites is None:
        sites = ["caltech", "jpl"]
    
    if periods is None:
        periods = [
            (datetime(2018, 9, 1, tzinfo=pytz.utc), datetime(2018, 12, 31, tzinfo=pytz.utc), "Sep-Dec 2018"),
            (datetime(2019, 1, 1, tzinfo=pytz.utc), datetime(2019, 6, 30, tzinfo=pytz.utc), "Jan-Jun 2019"),
            (datetime(2019, 7, 1, tzinfo=pytz.utc), datetime(2019, 12, 31, tzinfo=pytz.utc), "Jul-Dec 2019"),
            (datetime(2021, 1, 1, tzinfo=pytz.utc), datetime(2021, 6, 30, tzinfo=pytz.utc), "Jan-Jun 2021"),
        ]
    
    client = acndata.DataClient(api_token)
    all_sessions = []
    
    for start, end, label in periods:
        for site in sites:
            try:
                sessions = list(client.get_sessions_by_time(site=site, start=start, end=end))
                print(f"  {site} {label}: {len(sessions)} sessions")
                all_sessions.extend(sessions)
            except Exception as e:
                print(f"  {site} {label}: Error - {e}")
    
    print(f"\nTotal raw sessions: {len(all_sessions)}")
    
    # Convert to clean records
    records = []
    for s in all_sessions:
        try:
            conn_time = s.get('connectionTime', '')
            disc_time = s.get('disconnectTime', '')
            kwh = s.get('kWhDelivered', 0)
            
            if not conn_time or not disc_time:
                continue
            
            records.append({
                'session_id': s.get('sessionID', ''),
                'station_id': s.get('stationID', ''),
                'site': s.get('siteID', ''),
                'connection_time': conn_time,
                'disconnect_time': disc_time,
                'kwh_delivered': float(kwh) if kwh else 0,
            })
        except:
            continue
    
    df = pd.DataFrame(records)
    
    # Parse timestamps
    df['arrival'] = pd.to_datetime(df['connection_time'])
    df['departure'] = pd.to_datetime(df['disconnect_time'])
    df['arrival_hour'] = df['arrival'].dt.hour + df['arrival'].dt.minute / 60.0
    df['departure_hour'] = df['departure'].dt.hour + df['departure'].dt.minute / 60.0
    df['duration_hours'] = (df['departure'] - df['arrival']).dt.total_seconds() / 3600
    df['date'] = df['arrival'].dt.date
    
    # Filter valid sessions
    df = df[
        (df['kwh_delivered'] > 0.5) &
        (df['duration_hours'] > 0.5) &
        (df['duration_hours'] < 24)
    ].copy()
    
    print(f"Valid sessions: {len(df)}")
    return df


def build_training_scenarios(df, max_scenarios=200):
    """
    Build training scenarios from ACN-Data sessions.
    Each scenario = 1 day with 5 chargers.
    """
    daily = df.groupby('date').size().reset_index(name='count')
    valid_days = daily[daily['count'] >= 5]['date'].tolist()
    print(f"Days with 5+ sessions: {len(valid_days)}")
    
    scenarios = []
    for day in valid_days[:max_scenarios]:
        day_df = df[df['date'] == day].sample(n=5, replace=True)
        
        charger_data = []
        for _, row in day_df.iterrows():
            battery_kwh = 60.0
            soc_change = (row['kwh_delivered'] / battery_kwh) * 100
            soc_init = max(10, min(80, 90 - soc_change))
            
            charger_data.append({
                'soc_init': round(soc_init, 1),
                'soc_target': 90.0,
                'max_power': min(7.4, 11.0),
                'battery_kwh': battery_kwh,
                'arrival_hour': round(row['arrival_hour'], 2),
                'departure_hour': round(row['departure_hour'], 2),
                'duration_hours': round(row['duration_hours'], 2),
                'real_energy_kwh': round(row['kwh_delivered'], 2),
            })
        
        scenarios.append({
            'date': str(day),
            'charger_data': charger_data,
        })
    
    print(f"Scenarios created: {len(scenarios)}")
    return scenarios


def save_acn_data_to_s3(df, scenarios):
    """Save ACN-Data to S3."""
    df.to_csv('/tmp/acn_sessions.csv', index=False)
    with open('/tmp/acn_sessions.csv', 'rb') as f:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key='real-data/acn-sessions.csv',
            Body=f.read(),
            ContentType='text/csv'
        )
    
    s3.put_object(
        Bucket=S3_BUCKET,
        Key='real-data/acn-scenarios.json',
        Body=json.dumps(scenarios, indent=2),
        ContentType='application/json'
    )
    print(f"Saved to S3: {len(df)} sessions, {len(scenarios)} scenarios")


# ═══════════════════════════════════════════════════════════════
# 2. ENTSO-E — Day-Ahead Electricity Prices
# ═══════════════════════════════════════════════════════════════

def fetch_entsoe_prices(token, months=None):
    """
    Fetch Day-Ahead prices from ENTSO-E Transparency Platform.
    DE-LU bidding zone (covers Luxembourg).
    
    Args:
        token: ENTSO-E API security token
        months: list of (start, end, label) tuples
    
    Returns:
        DataFrame with price data
    """
    DOMAIN = "10Y1001A1001A82H"
    
    if months is None:
        months = [
            ("202401010000", "202402010000", "Jan 2024"),
            ("202407010000", "202408010000", "Jul 2024"),
            ("202410010000", "202411010000", "Oct 2024"),
        ]
    
    all_prices = []
    
    for start, end, label in months:
        print(f"  Fetching {label}...", end=" ", flush=True)
        
        url = (
            f"https://web-api.tp.entsoe.eu/api?"
            f"documentType=A44"
            f"&in_Domain={DOMAIN}"
            f"&out_Domain={DOMAIN}"
            f"&periodStart={start}"
            f"&periodEnd={end}"
            f"&securityToken={token}"
        )
        
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code != 200:
                print(f"HTTP {resp.status_code}")
                continue
            
            root = ET.fromstring(resp.content)
            ns = {'ns': 'urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3'}
            
            count = 0
            for ts in root.findall('.//ns:TimeSeries', ns):
                for period in ts.findall('ns:Period', ns):
                    start_str = period.find('ns:timeInterval/ns:start', ns).text
                    date = start_str[:10]
                    
                    for point in period.findall('ns:Point', ns):
                        pos = int(point.find('ns:position', ns).text)
                        price = float(point.find('ns:price.amount', ns).text)
                        hour = (pos - 1) // 4 if pos <= 96 else pos - 1
                        minute = ((pos - 1) % 4) * 15 if pos <= 96 else 0
                        
                        all_prices.append({
                            'date': date,
                            'hour': f"{hour:02d}:{minute:02d}",
                            'price_eur_mwh': price,
                        })
                        count += 1
            
            print(f"{count} prices ✓")
        except Exception as e:
            print(f"Error: {e}")
    
    df = pd.DataFrame(all_prices)
    print(f"\nTotal: {len(df)} price points")
    
    if len(df) > 0:
        print(f"  Min: {df['price_eur_mwh'].min():.1f} EUR/MWh")
        print(f"  Max: {df['price_eur_mwh'].max():.1f} EUR/MWh")
        print(f"  Avg: {df['price_eur_mwh'].mean():.1f} EUR/MWh")
        print(f"  Negative: {(df['price_eur_mwh'] < 0).sum()} occurrences")
    
    return df, all_prices


def save_entsoe_to_s3(df, all_prices):
    """Save ENTSO-E prices to S3."""
    s3.put_object(
        Bucket=S3_BUCKET,
        Key='real-data/entsoe-prices-2024.json',
        Body=json.dumps(all_prices),
        ContentType='application/json'
    )
    
    df.to_csv('/tmp/entsoe_prices.csv', index=False)
    with open('/tmp/entsoe_prices.csv', 'rb') as f:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key='real-data/entsoe-prices-2024.csv',
            Body=f.read(),
            ContentType='text/csv'
        )
    print("Saved ENTSO-E prices to S3 ✓")


# ═══════════════════════════════════════════════════════════════
# 3. PVGIS — Solar PV Generation
# ═══════════════════════════════════════════════════════════════

def fetch_pvgis(lat=49.48, lon=6.08, peakpower=10, angle=35):
    """
    Fetch PV generation data from EU PVGIS database.
    
    Default: Dudelange, Luxembourg, 10 kWp, south-facing, 35° tilt
    
    Returns:
        DataFrame with hourly PV data, hourly profile dict
    """
    url = (
        f"https://re.jrc.ec.europa.eu/api/v5_2/seriescalc?"
        f"lat={lat}&lon={lon}"
        f"&peakpower={peakpower}"
        f"&loss=14&angle={angle}&aspect=0"
        f"&outputformat=json&pvcalculation=1"
    )
    
    print(f"Fetching PVGIS data for ({lat}, {lon}), {peakpower} kWp...")
    resp = requests.get(url, timeout=60)
    
    if resp.status_code != 200:
        print(f"PVGIS Error: {resp.status_code}")
        return None, None
    
    data = resp.json()
    hourly = data.get('outputs', {}).get('hourly', [])
    print(f"Hourly data points: {len(hourly)}")
    
    if not hourly:
        return None, None
    
    df = pd.DataFrame(hourly)
    df['datetime'] = pd.to_datetime(df['time'], format='%Y%m%d:%H%M')
    df['month'] = df['datetime'].dt.month
    df['hour'] = df['datetime'].dt.hour
    df['day_of_year'] = df['datetime'].dt.dayofyear
    df['power_kw'] = df['P'] / 1000.0
    
    print(f"\n=== PVGIS Statistics ({peakpower} kWp) ===")
    print(f"  Max power:     {df['power_kw'].max():.2f} kW")
    print(f"  Avg power:     {df['power_kw'].mean():.2f} kW")
    print(f"  Annual energy: {df['power_kw'].sum():.0f} kWh")
    
    # Hourly profile by month
    hourly_profile = df.groupby(['month', 'hour'])['power_kw'].mean().reset_index()
    hourly_dict = {}
    for _, row in hourly_profile.iterrows():
        key = f"{int(row['month']):02d}-{int(row['hour']):02d}"
        hourly_dict[key] = round(row['power_kw'], 3)
    
    return df, hourly_dict


def save_pvgis_to_s3(df, hourly_dict):
    """Save PVGIS data to S3."""
    df.to_csv('/tmp/pvgis.csv', index=False)
    with open('/tmp/pvgis.csv', 'rb') as f:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key='real-data/pvgis-dudelange-10kwp.csv',
            Body=f.read(),
            ContentType='text/csv'
        )
    
    s3.put_object(
        Bucket=S3_BUCKET,
        Key='real-data/pvgis-hourly-profile.json',
        Body=json.dumps(hourly_dict, indent=2),
        ContentType='application/json'
    )
    print("Saved PVGIS data to S3 ✓")


# ═══════════════════════════════════════════════════════════════
# 4. Generate Realistic Price Profiles
# ═══════════════════════════════════════════════════════════════

def generate_realistic_prices():
    """Generate a realistic 24h Day-Ahead price profile (EUR/MWh)."""
    import random
    
    base = [
        28, 25, 22, 20, 19, 22,   # 00-05: night low
        35, 55, 75, 85, 80, 70,   # 06-11: morning ramp
        65, 60, 55, 58, 65, 80,   # 12-17: midday dip
        95, 90, 75, 55, 40, 32    # 18-23: evening peak
    ]
    prices = [max(0, p * (1 + random.gauss(0, 0.2))) for p in base]
    
    if random.random() < 0.1:
        spike_hour = random.choice([7, 8, 17, 18, 19])
        prices[spike_hour] = random.uniform(200, 350)
    
    if random.random() < 0.05:
        for h in range(10, 15):
            prices[h] = random.uniform(-20, 5)
    
    return prices


def add_prices_to_scenarios(scenarios, entsoe_prices=None):
    """Add price profiles to training scenarios."""
    import random
    
    if entsoe_prices and len(entsoe_prices) > 0:
        # Use real ENTSO-E prices grouped by date
        df = pd.DataFrame(entsoe_prices)
        dates = df['date'].unique()
        
        for sc in scenarios:
            random_date = np.random.choice(dates)
            day_prices = df[df['date'] == random_date].sort_values('hour')
            
            hourly = [80.0] * 24
            for _, row in day_prices.iterrows():
                h = int(row['hour'].split(':')[0])
                hourly[h] = row['price_eur_mwh']
            
            sc['prices'] = hourly
    else:
        # Use synthetic realistic prices
        for sc in scenarios:
            sc['prices'] = generate_realistic_prices()
    
    return scenarios
