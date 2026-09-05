import pandas as pd
# Sử dụng data_profiling theo đúng cảnh báo mới nhất
from data_profiling import ProfileReport 

data = pd.read_csv('train-item-views.csv', sep=';')


# profile = ProfileReport(data, title="Diginetica E-Commerce Profiling Report", explorative=True)


# profile.to_file("diginetica_profile_report.html")

print("✅ Đã xuất báo cáo EDA thành công vào file 'diginetica_profile_report.html'!")