"""
Utility functions for EnerTEF Neural Morphogenesis.
"""

import json
import boto3

S3_BUCKET = 'enertef-datalake-raw'
s3 = boto3.client('s3')


def load_scenarios_from_s3(key='real-data/acn-scenarios.json'):
    """Load training scenarios from S3."""
    obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
    scenarios = json.loads(obj['Body'].read().decode('utf-8'))
    print(f"Loaded {len(scenarios)} scenarios from s3://{S3_BUCKET}/{key}")
    return scenarios


def load_prices_from_s3(key='real-data/entsoe-prices-2024.json'):
    """Load ENTSO-E prices from S3."""
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
        prices = json.loads(obj['Body'].read().decode('utf-8'))
        print(f"Loaded {len(prices)} price points from S3")
        return prices
    except Exception as e:
        print(f"Could not load prices: {e}")
        return None


def load_pvgis_from_s3(key='real-data/pvgis-hourly-profile.json'):
    """Load PVGIS hourly profile from S3."""
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=key)
        profile = json.loads(obj['Body'].read().decode('utf-8'))
        print(f"Loaded PVGIS profile ({len(profile)} entries) from S3")
        return profile
    except Exception as e:
        print(f"Could not load PVGIS: {e}")
        return None


def update_lambda_params(learned_params, lambda_name='enertef-reaction-diffusion',
                         bucket='enertef-ontology-abdelhaq', key='config/topology.json'):
    """
    Update the RD Lambda function's topology.json with learned parameters.
    
    Args:
        learned_params: dict with D_u, D_v, a, epsilon, gamma, s_base
        lambda_name: name of the Lambda to update
        bucket: S3 bucket containing topology.json
        key: S3 key for topology.json
    """
    # Load current topology
    obj = s3.get_object(Bucket=bucket, Key=key)
    topology = json.loads(obj['Body'].read().decode('utf-8'))
    
    # Update parameters
    topology['diffusion']['D_u'] = learned_params['D_u']
    topology['diffusion']['D_v'] = learned_params['D_v']
    topology['reaction']['a'] = learned_params['a']
    topology['reaction']['epsilon'] = learned_params['epsilon']
    topology['reaction']['gamma'] = learned_params['gamma']
    topology['reaction']['signal_prix_base'] = learned_params['s_base']
    
    # Save back
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(topology, indent=2),
        ContentType='application/json'
    )
    
    print(f"Updated topology.json in s3://{bucket}/{key}")
    print(f"  D_u: {learned_params['D_u']:.4f}")
    print(f"  D_v: {learned_params['D_v']:.4f}")
    print(f"  a:   {learned_params['a']:.4f}")
    print(f"  ε:   {learned_params['epsilon']:.4f}")
    print(f"  γ:   {learned_params['gamma']:.4f}")
    print(f"  s:   {learned_params['s_base']:.4f}")
    print(f"\nThe Lambda '{lambda_name}' will use these parameters on next invocation.")
