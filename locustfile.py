import random
from locust import HttpUser, task, between

# Product IDs from the Google Online Boutique catalog
PRODUCTS = [
    "OLJCESPC7Z",  # Sunglasses
    "66VCHSJNUP",  # Tank Top
    "1YMWWN1N4O",  # Watch
    "L9ECAV7KIM",  # Loafers
    "2ZYFJ3GM2N",  # Hairdryer
    "0PUK6V6EV0",  # Candle Holder
    "LS4PSXUNUM",  # Salt & Pepper Shakers
    "9SIQT8TOJO",  # Bamboo Glass Jar
    "6E92ZMYYFZ",  # Mug
]

CURRENCIES = ["USD", "EUR", "JPY", "GBP", "CAD"]


class BoutiqueShopperUser(HttpUser):
    # Simulated user think time between requests (1 to 3 seconds)
    wait_time = between(1, 3)

    def on_start(self):
        """Initialize user session cookie upon arrival."""
        self.client.get("/")

    @task(10)
    def browse_homepage(self):
        """Most frequent user action: view homepage."""
        self.client.get("/")

    @task(6)
    def view_product(self):
        """View details of a random product."""
        product_id = random.choice(PRODUCTS)
        self.client.get(f"/product/{product_id}", name="/product/[id]")

    @task(3)
    def change_currency(self):
        """Switch display currency."""
        currency = random.choice(CURRENCIES)
        self.client.post("/setCurrency", data={"currency_code": currency}, name="/setCurrency")

    @task(4)
    def view_cart(self):
        """View shopping cart."""
        self.client.get("/cart")

    @task(3)
    def add_to_cart(self):
        """Add a random quantity of a product to the cart."""
        product_id = random.choice(PRODUCTS)
        self.client.post("/cart", data={"product_id": product_id, "quantity": random.randint(1, 3)}, name="/cart/add")

    @task(1)
    def checkout(self):
        """Least frequent but heaviest operation: place order and process payment."""
        # Ensure at least one item is in the cart before checkout
        product_id = random.choice(PRODUCTS)
        self.client.post("/cart", data={"product_id": product_id, "quantity": 1}, name="/cart/add")

        # Submit checkout form (triggers checkout, payment, shipping, and email services)
        self.client.post("/cart/checkout", data={
            "email": "research-benchmark@example.com",
            "street_address": "1600 Amphitheatre Pkwy",
            "zip_code": "94043",
            "city": "Mountain View",
            "state": "CA",
            "country": "United States",
            "credit_card_number": "1234567890123456",
            "credit_card_expiration_month": "11",
            "credit_card_expiration_year": "2028",
            "credit_card_cvv": "123"
        }, name="/cart/checkout")
