# Log nhập từ Google Drive

Đây là bản sắp xếp của `logs.zip` ở thư mục gốc workspace. Tệp ZIP gốc được giữ nguyên.

- 157 tệp được đối chiếu. Trong đó 88 tệp có bản trùng SHA-256 trong workspace, 62 tệp cùng tên nhưng khác SHA-256 và 7 tệp chưa tìm thấy bản sao trong các thư mục log đã kiểm tra.
- [Bảng đối chiếu từng tệp](doi_chieu_tep.csv) ghi vị trí gốc, đường dẫn trong workspace và SHA-256. Đường dẫn tính từ gốc repo. Cột `git_tracked` cho biết đích đã được Git theo dõi lúc nhập.
- [Phase 7](phase7) giữ riêng các lượt kiểm thử theo tên trong bản Drive, bao gồm [gói kết quả corrected](phase7/corrected_20261109_102954_3d28ad/corrected_20261109_102954_3d28ad_results.zip). Các ZIP con được kiểm CRC và giữ nguyên dạng nén.
- [Các giai đoạn trước](giai_doan_truoc) gồm các bản log và báo cáo từ Drive. [Nhật ký chung](nhat_ky_chung) giữ các tệp ở cấp gốc của thư mục log.

Tệp cùng tên nhưng khác SHA-256 được giữ như một bản riêng. Khi trích số liệu hiện hành, dùng hồ sơ đã được chọn trong [danh mục log dự án](../README.md). Trùng SHA-256 chỉ xác nhận nội dung tệp giống nhau. Bản này kiểm kê `logs.zip` và không đại diện cho toàn bộ `Fatformer/phase7/`, `checkpoint/` hoặc `audit_reports/` trên Drive.

SHA-256 của `logs.zip`: `6b73ba12e14852dc6da225683c3ce7f05d0bb0bff623ad8206a777855938c1c8`
