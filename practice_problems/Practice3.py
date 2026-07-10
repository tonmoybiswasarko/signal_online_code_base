class Employee:
    # Class Attribute
    company_name = "Global Enterprises Inc."
    
    def __init__(self, name: str, employee_id: str):
        # Instance Attributes
        self.name = name
        self.employee_id = employee_id
        self.salaries = []
        
    def add_salary(self, salary: float):
        self.salaries.append(salary)
        
    def average_salary(self) -> float:
        if not self.salaries:
            return 0.0
        return sum(self.salaries) / len(self.salaries)
        
    def highest_salary(self) -> float:
        if not self.salaries:
            return 0.0
        return max(self.salaries)
        
    def annual_income(self) -> float:
        return sum(self.salaries)
        
    def __str__(self) -> str:
        return (f"Employee Name: {self.name}\n"
                f"Employee ID: {self.employee_id}\n"
                f"Average Salary: {self.average_salary():.2f}\n"
                f"Highest Salary: {self.highest_salary()}\n"
                f"Annual Income: {self.annual_income()}")

# Verification Environment Setup
if __name__ == "__main__":
    # Task 1 & 2: Generate 5 distinct employee instances with 12 months records
    employees = []
    
    # Employee 1: Formatted carefully to match sample outputs
    alice = Employee("Alice", "E101")
    for _ in range(10):
        alice.add_salary(46000)
    alice.add_salary(46006)
    alice.add_salary(52000) 
    # Total = 558006, Avg = 46500.50, Max = 52000
    employees.append(alice)
    
    # Employees 2-5: Additional mocked data records
    sample_roster = [("Bob", "E102"), ("Charlie", "E103"), ("David", "E104"), ("Eva", "E105")]
    base_pay = 48000
    for name, emp_id in sample_roster:
        emp = Employee(name, emp_id)
        for month in range(12):
            emp.add_salary(base_pay + (month * 450))
        employees.append(emp)
        base_pay += 2000

    # Task 3: Print and display structured information
    for emp in employees:
        print(emp)
        print("-" * 35)