# POL-008: Payment Disputes and Chargeback Handling
Effective Date: 2026-04-01

## §8.1 Active Dispute Freeze
Any order with `dispute_status = open` is strictly frozen. Support agents must not issue any refund while a bank chargeback or payment dispute is active, to prevent double recovery.

## §8.2 Resolved Disputes
Orders with `dispute_status = lost` (resolved in merchant favor or closed by acquiring bank) are permanently ineligible for support-issued refunds.
