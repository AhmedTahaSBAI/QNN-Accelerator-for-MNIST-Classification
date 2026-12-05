library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity requantizer is
    Port (
        clk         : in  STD_LOGIC;
        rst         : in  STD_LOGIC;
        en        : in  STD_LOGIC;

        -- INT32 accumulator input
        acc_in      : in  SIGNED(31 downto 0);

        -- Fixed-point multiplier
        multiplier  : in  SIGNED(31 downto 0);

        -- Right shift amount
        shift       : in  INTEGER range 0 to 31;

        -- Output zero-point
        zero_point  : in  SIGNED(7 downto 0);

        -- Final INT8 output
        y_out       : out SIGNED(7 downto 0);
        valid_out   : out STD_LOGIC
    );
end requantizer;

architecture Behavioral of requantizer is

    ----------------------------------------------------------------
    -- Pipeline registers
    ----------------------------------------------------------------
    signal mult_result    : SIGNED(63 downto 0);
    signal shifted_result : SIGNED(31 downto 0);
    signal zp_added       : SIGNED(31 downto 0);
    signal saturated      : SIGNED(7 downto 0);

    ----------------------------------------------------------------
    -- Valid pipeline
    ----------------------------------------------------------------
    signal v1, v2, v3, v4 : STD_LOGIC := '0';

begin

    ----------------------------------------------------------------
    -- Stage 1 : Multiply
    ----------------------------------------------------------------
    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then
                mult_result <= (others => '0');
                v1 <= '0';

            else

                

                v1 <= en ;

                if en = '1' then
                    mult_result <= acc_in * multiplier;
                end if;

            end if;

        end if;
    end process;

    ----------------------------------------------------------------
    -- Stage 2 : Arithmetic right shift
    ----------------------------------------------------------------
    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then
                shifted_result <= (others => '0');
                v2 <= '0';

            else

                v2 <= v1;

                if v1 = '1' then
                    shifted_result <= resize(
                        shift_right(mult_result, shift),
                        32
                    );
                end if;

            end if;

        end if;
    end process;

    ----------------------------------------------------------------
    -- Stage 3 : Add zero-point
    ----------------------------------------------------------------
    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then
                zp_added <= (others => '0');
                v3 <= '0';

            else

                v3 <= v2;

                if v2 = '1' then
                    zp_added <= shifted_result +
                                 resize(zero_point, 32);
                end if;

            end if;

        end if;
    end process;

    ----------------------------------------------------------------
    -- Stage 4 : Saturation to INT8
    ----------------------------------------------------------------
    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then
                saturated <= (others => '0');
                v4 <= '0';
                

            else

                v4 <= v3;

                if v3 = '1' then

                    if zp_added > to_signed(127, 32) then
                        saturated <= to_signed(127, 8);

                    elsif zp_added < to_signed(-128, 32) then
                        saturated <= to_signed(-128, 8);

                    else
                        saturated <= resize(zp_added, 8);

                    end if;

                end if;

            end if;

        end if;
    end process;

    ----------------------------------------------------------------
    -- Outputs
    ----------------------------------------------------------------
    y_out <= saturated;
    valid_out <= v4;


end Behavioral;
