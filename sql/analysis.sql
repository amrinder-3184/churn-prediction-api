-- Q1: What is the overall churn rate?
SELECT
    COUNT(*) AS customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END), 1) AS churn_rate_pct
FROM customers;

-- Q2: How does churn rate differ by contract type?
SELECT
    Contract,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END), 1) AS churn_rate_pct
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- Q3: Are new customers more likely to churn than long-term ones?
SELECT
    CASE
        WHEN tenure < 12 THEN '0-11 months'
        WHEN tenure < 24 THEN '12-23 months'
        WHEN tenure < 48 THEN '24-47 months'
        ELSE '48+ months'
    END AS tenure_group,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END), 1) AS churn_rate_pct
FROM customers
GROUP BY tenure_group
ORDER BY tenure_group;

-- Q4: Which payment methods have the highest churn rate?
SELECT
    PaymentMethod,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END), 1) AS churn_rate_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- Q5: How much monthly revenue do we lose to churn, by internet service?
SELECT
    InternetService,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 0) AS lost_monthly_revenue,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END)
          / SUM(MonthlyCharges), 1) AS pct_of_revenue_lost
FROM customers
GROUP BY InternetService
ORDER BY lost_monthly_revenue DESC;
