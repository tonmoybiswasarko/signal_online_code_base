import sys

def solve_patient_visits():
    # input_data = sys.stdin.read().split()
    N = int(input())

    visits = []
    patient_records = {}
    
    # Task 1 & 2: Process data and populate the list and dictionary
    for _ in range(N):
        input_data = input().split()
        name = input_data[0]
        severity = int(input_data[1])
        treatment_time = int(input_data[2])
        
        # 1. Store visit as a tuple inside a list
        visits.append((name, severity, treatment_time))
        
        # 2. Build tracking summary dictionary
        if name not in patient_records:
            patient_records[name] = {
                'total_treatment_time': 0,
                'total_severity_score': 0
            }
        patient_records[name]['total_treatment_time'] += treatment_time
        patient_records[name]['total_severity_score'] += severity

    # Task 3: Print summary sorted alphabetically by name
    sorted_names = sorted(patient_records.keys())
    for name in sorted_names:
        total_time = patient_records[name]['total_treatment_time']
        total_sev = patient_records[name]['total_severity_score']
        print(f"{name} {total_time} {total_sev}")
        
    # Task 4: Identify and print the top patient
    top_patient = None
    max_severity = -1
    
    # Iterating through sorted list handles lexicographical ties automatically
    for name in sorted_names:
        score = patient_records[name]['total_severity_score']
        if score > max_severity:
            max_severity = score
            top_patient = name
            
    if top_patient:
        print(f"TOP {top_patient} {max_severity}")

if __name__ == "__main__":
    solve_patient_visits()