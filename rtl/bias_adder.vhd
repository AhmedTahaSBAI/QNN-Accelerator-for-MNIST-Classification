library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

-- ============================================================
-- Bias Adder for QNN Neuron (post-MAC accumulation)
-- ============================================================
-- Adds bias ONCE after full accumulation
-- Controlled by enable signal from FSM
-- ============================================================

entity bias_adder is
    port (
        clk      : in  STD_LOGIC;
        rst      : in  STD_LOGIC;
        en       : in  STD_LOGIC;
        neuron_enable : in std_logic;
        acc_in   : in  SIGNED(31 downto 0);
        bias     : in  SIGNED(31 downto 0);

        acc_out  : out SIGNED(31 downto 0)
    );
end entity;

architecture rtl of bias_adder is

    signal result : SIGNED(31 downto 0);

    attribute use_dsp : string;
    attribute use_dsp of result : signal is "no";

begin

    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                result <= (others => '0');
            else

                if en = '1' and neuron_enable = '1' then
                    result <= acc_in + bias;
                end if;

            end if;
        end if;
    end process;

    acc_out <= result;

end architecture;
