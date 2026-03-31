import pandas as pd
import numpy as np

# Read raw sensor data
data = []
with open('sensor_data.csv', 'r') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 3:
            try:
                time = int(parts[0])
                sender = int(parts[1])
                data_len = int(parts[2].split(':')[0].strip().split(',')[0])
                data.append({
                    'time': time,
                    'sender_id': sender,
                    'data_length': data_len,
                    'motion': 1 if data_len > 20 else 0
                })
            except:
                pass

# Create dataframe
df = pd.DataFrame(data)
print("Parsed Data:")
print(df.head(10))
print(f"\nTotal records: {len(df)}")
print(f"\nMotion detected: {df['motion'].sum()}")
print(f"No motion: {len(df) - df['motion'].sum()}")

# Save parsed data
df.to_csv('/home/satvi/parsed_data.csv', index=False)
print("\nParsed data saved to parsed_data.csv!")
