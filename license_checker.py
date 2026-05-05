from modules.utils.license_manager import VisionAILicenseValidator

validator = VisionAILicenseValidator()

license_key = "550f00c0f94c09a05d477ae0d12c2f8f397602c3fa3d0ec7285b0e95d62c5afb2c756dc48a4b09c02a407a89d5215ff8510206cbe43a0bc12e4e7692a23555fd247374b7fa3c11b62c420ce0d52f5d"
module = 2
customer_id = 12345

result = validator.validate(license_key, module, customer_id)

if result["status"]:
    print("License VALID")
    print("Data:", result["data"])
else:
    print("License INVALID")
    print("Error:", result["error"])