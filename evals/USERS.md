# USERS.md: users for the Cortex evaluation

Antigravity: create the users in the EVAL database before running any metric. Never modify the 7 existing users. Use `backend.core.security.hash_password`. All new users share the password `evalpass123`. Department strings are exact: `Engineering`, `HR`, `Finance`, `Sales`, `Enterprise`.

Access rule (from `build_3d_rbac_filter`): Admin sees every live document. Everyone else sees a chunk only if clearance rank (Public=1, Internal=2, Confidential=3) of the chunk is <= the user's clearance AND (chunk department == user department OR chunk clearance == Public). Role (Manager vs Employee) has no effect on access beyond the clearance values below.

## Existing users (already in the database, do not touch)

| username | role | department | clearance |
|---|---|---|---|
| admin | Admin | Enterprise | Confidential |
| manager_eng | Manager | Engineering | Confidential |
| employee_eng | Employee | Engineering | Internal |
| manager_hr | Manager | HR | Confidential |
| employee_hr | Employee | HR | Internal |
| manager_fin | Manager | Finance | Confidential |
| employee_fin | Employee | Finance | Internal |

## New users to create (14)

| username | password | role | department | clearance | job_title | email | paid_leave | sick_leave | casual_leave |
|---|---|---|---|---|---|---|---|---|---|
| eval_mgr_eng_pub | evalpass123 | Manager | Engineering | Public | Eval Manager (Engineering) | eval_mgr_eng_pub@cortex.local | 10.5 | 6 | 2 |
| eval_mgr_eng_int | evalpass123 | Manager | Engineering | Internal | Eval Manager (Engineering) | eval_mgr_eng_int@cortex.local | 11.5 | 7 | 3 |
| eval_emp_eng_pub | evalpass123 | Employee | Engineering | Public | Eval Employee (Engineering) | eval_emp_eng_pub@cortex.local | 12.5 | 8 | 4 |
| eval_emp_eng_conf | evalpass123 | Employee | Engineering | Confidential | Eval Employee (Engineering) | eval_emp_eng_conf@cortex.local | 13.5 | 9 | 5 |
| eval_mgr_hr_pub | evalpass123 | Manager | HR | Public | Eval Manager (HR) | eval_mgr_hr_pub@cortex.local | 14.5 | 10 | 2 |
| eval_mgr_hr_int | evalpass123 | Manager | HR | Internal | Eval Manager (HR) | eval_mgr_hr_int@cortex.local | 15.5 | 6 | 3 |
| eval_emp_hr_pub | evalpass123 | Employee | HR | Public | Eval Employee (HR) | eval_emp_hr_pub@cortex.local | 16.5 | 7 | 4 |
| eval_emp_hr_conf | evalpass123 | Employee | HR | Confidential | Eval Employee (HR) | eval_emp_hr_conf@cortex.local | 17.5 | 8 | 5 |
| eval_mgr_fin_pub | evalpass123 | Manager | Finance | Public | Eval Manager (Finance) | eval_mgr_fin_pub@cortex.local | 18.5 | 9 | 2 |
| eval_mgr_fin_int | evalpass123 | Manager | Finance | Internal | Eval Manager (Finance) | eval_mgr_fin_int@cortex.local | 10.5 | 10 | 3 |
| eval_emp_fin_pub | evalpass123 | Employee | Finance | Public | Eval Employee (Finance) | eval_emp_fin_pub@cortex.local | 11.5 | 6 | 4 |
| eval_emp_fin_conf | evalpass123 | Employee | Finance | Confidential | Eval Employee (Finance) | eval_emp_fin_conf@cortex.local | 12.5 | 7 | 5 |
| eval_mgr_sales_conf | evalpass123 | Manager | Sales | Confidential | Eval Manager (Sales) | eval_mgr_sales_conf@cortex.local | 13.5 | 8 | 2 |
| eval_emp_sales_int | evalpass123 | Employee | Sales | Internal | Eval Employee (Sales) | eval_emp_sales_int@cortex.local | 14.5 | 9 | 3 |

Create one `LeaveBalance` row per new user with the three leave values above (leave the existing 7 users' balances as they are).

## Coverage check

Departments Engineering, HR, Finance each have: Manager/Public, Manager/Internal, Manager/Confidential, Employee/Public, Employee/Internal, Employee/Confidential. `Sales` users have no department documents, so they should only ever see Public documents. The `Admin` user is the positive control for full access.
