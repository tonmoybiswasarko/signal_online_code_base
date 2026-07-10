def analyze_sales_performance():
    # 1. Take Inputs
    S = int(input().strip())
    M = int(input().strip())
    
    A = []
    for _ in range(S):
        row = list(map(int, input().strip().split()))
        A.append(row)
        
    target_sales = list(map(int, input().strip().split()))
    K = int(input().strip())

    # 2. Compute the achievement percentage matrix and grade counts
    P = []
    grades = {"Excellent": 0, "Good": 0, "Average": 0, "Poor": 0}
    sp_averages = []

    for i in range(S):
        p_row = []
        for j in range(M):
            # Compute percentage: 100 * (A[i,j] / target_sales[j])
            pct = 100 * A[i][j] / target_sales[j]
            p_row.append(pct)
            
            # Grade classification
            if pct >= 90:
                grades["Excellent"] += 1
            elif pct >= 75:
                grades["Good"] += 1
            elif pct >= 60:
                grades["Average"] += 1
            else:
                grades["Poor"] += 1
                
        P.append(p_row)
        
        # Pre-compute salesperson averages for later
        avg_pct = sum(p_row) / M
        sp_averages.append((avg_pct, i))

    # 3. Print Percentage Matrix
    print("Percentage Matrix")
    for row in P:
        print(" ".join(f"{val:.2f}" for val in row))

    # 4. Print Salesperson Summary
    print("Salesperson Summary")
    for i in range(S):
        avg = sum(P[i]) / M
        best_product = P[i].index(max(P[i]))
        print(f"Salesperson {i}: Average = {avg:.2f} Best Product = {best_product}")

    # 5. Print Product Summary
    print("Product Summary")
    for j in range(M):
        prod_percentages = [P[i][j] for i in range(S)]
        avg = sum(prod_percentages) / S
        top_sp = prod_percentages.index(max(prod_percentages))
        print(f"Product {j}: Average = {avg:.2f} Top Salesperson = {top_sp}")

    # 6. Print Top K Salespersons
    print(f"Top {K} Salespersons")
    # Sort salespersons by average descending, breaking ties with their ID
    sp_averages.sort(key=lambda x: (-x[0], x[1]))
    for i in range(K):
        print(sp_averages[i][1])

    # 7. Print Grade Count
    print("Grade Count")
    print(f"Excellent: {grades['Excellent']}")
    print(f"Good: {grades['Good']}")
    print(f"Average: {grades['Average']}")
    print(f"Poor: {grades['Poor']}")


if __name__ == '__main__':
    analyze_sales_performance()